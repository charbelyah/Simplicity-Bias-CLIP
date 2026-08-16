# author: Zhiyuan Yan
# email: zhiyuanyan@link.cuhk.edu.cn
# date: 2023-03-30
# description: training code.

import os
import argparse
from pathlib import Path
from os.path import join
import cv2
import random
import datetime
import time
import yaml
from tqdm import tqdm
import numpy as np
from datetime import timedelta
from copy import deepcopy
from PIL import Image as pil_image

import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.utils.data
import torch.optim as optim
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist

from optimizor.SAM import SAM
from optimizor.LinearLR import LinearDecayLR

from dataset.abstract_dataset import DeepfakeAbstractBaseDataset

from trainer.trainer import Trainer

from detectors import DETECTOR
from metrics.utils import parse_metric_for_print
from logger import create_logger, RankFilter


PROJECT_ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description='Train the Simplicity-Bias-aware CLIP detector.')
parser.add_argument('--detector_path', type=Path,
                    default=PROJECT_ROOT / 'config' / 'detector' / 'clip.yaml',
                    help='path to the detector YAML file')
parser.add_argument('--dataset-json-folder', '--dataset_json_folder', dest='dataset_json_folder', type=Path,
                    help='directory containing one <dataset>.json metadata file per dataset')
parser.add_argument('--dataset-root', '--dataset_root', dest='dataset_root', type=Path,
                    help='optional base directory for relative image paths in dataset metadata')
parser.add_argument('--log-dir', '--log_dir', dest='log_dir', type=Path,
                    help='directory for training logs and checkpoints (defaults to config log_dir)')
parser.add_argument("--train_dataset", nargs="+")
parser.add_argument("--test_dataset", nargs="+")
parser.add_argument('--no-save_ckpt', dest='save_ckpt', action='store_false', default=True)
parser.add_argument('--no-save_feat', dest='save_feat', action='store_false', default=True)
parser.add_argument("--ddp", action='store_true', default=False)
parser.add_argument('--local_rank', type=int, default=0)
args = parser.parse_args()
# torch.cuda.set_device(args.local_rank)


def init_seed(config):
    if config['manualSeed'] is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    if config['cuda']:
        torch.manual_seed(config['manualSeed'])
        torch.cuda.manual_seed_all(config['manualSeed'])


def prepare_training_data(config):
    # Only use the blending dataset class in training
    if 'dataset_type' in config and config['dataset_type'] == 'blend':
        print("Using SBI dataset for training!")
        train_set = SBIDataset(config, mode='train')
    elif 'dataset_type' in config and config['dataset_type'] == 'pair':
        train_set = pairDataset(config, mode='train')  # Only use the pair dataset class in training
    else:
        train_set = DeepfakeAbstractBaseDataset(
                    config=config,
                    mode='train',
                )

    if config['ddp']:
        sampler = DistributedSampler(train_set)
        train_data_loader = \
            torch.utils.data.DataLoader(
                dataset=train_set,
                batch_size=config['train_batchSize'],
                num_workers=int(config['workers']),
                collate_fn=train_set.collate_fn,
                sampler=sampler
            )
    else:
        train_data_loader = \
            torch.utils.data.DataLoader(
                dataset=train_set,
                batch_size=config['train_batchSize'],
                shuffle=True,
                num_workers=int(config['workers']),
                collate_fn=train_set.collate_fn,
                )
    return train_data_loader


def prepare_testing_data(config):
    def get_test_data_loader(config, test_name):
        # update the config dictionary with the specific testing dataset
        config = config.copy()  # create a copy of config to avoid altering the original one
        config['test_dataset'] = test_name  # specify the current test dataset
        test_set = DeepfakeAbstractBaseDataset(
                    config=config,
                    mode='test',
            )

        test_data_loader = \
            torch.utils.data.DataLoader(
                dataset=test_set,
                batch_size=config['test_batchSize'],
                shuffle=False,
                num_workers=int(config['workers']),
                collate_fn=test_set.collate_fn,
                drop_last = (test_name=='DeepFakeDetection'),
            )

        return test_data_loader

    test_data_loaders = {}
    for one_test_name in config['test_dataset']:
        test_data_loaders[one_test_name] = get_test_data_loader(config, one_test_name)
    return test_data_loaders


def choose_optimizer(model, config, params=None):
    opt_name = config['optimizer']['type']
    param_list = params if params is not None else model.parameters()
    if opt_name == 'sgd':
        optimizer = optim.SGD(
            params=param_list,
            lr=config['optimizer'][opt_name]['lr'],
            momentum=config['optimizer'][opt_name]['momentum'],
            weight_decay=config['optimizer'][opt_name]['weight_decay']
        )
        return optimizer
    elif opt_name == 'adam':
        optimizer = optim.Adam(
            params=param_list,
            lr=config['optimizer'][opt_name]['lr'],
            weight_decay=config['optimizer'][opt_name]['weight_decay'],
            betas=(config['optimizer'][opt_name]['beta1'], config['optimizer'][opt_name]['beta2']),
            eps=config['optimizer'][opt_name]['eps'],
            amsgrad=config['optimizer'][opt_name]['amsgrad'],
        )
        return optimizer
    elif opt_name == 'sam':
        optimizer = SAM(
            param_list,
            optim.SGD,
            lr=config['optimizer'][opt_name]['lr'],
            momentum=config['optimizer'][opt_name]['momentum'],
        )
    else:
        raise NotImplementedError('Optimizer {} is not implemented'.format(config['optimizer']))
    return optimizer


def choose_scheduler(config, optimizer):
    if config['lr_scheduler'] is None:
        return None
    elif config['lr_scheduler'] == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config['lr_step'],
            gamma=config['lr_gamma'],
        )
        return scheduler
    elif config['lr_scheduler'] == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config['lr_T_max'],
            eta_min=config['lr_eta_min'],
        )
        return scheduler
    elif config['lr_scheduler'] == 'linear':
        scheduler = LinearDecayLR(
            optimizer,
            config['nEpochs'],
            int(config['nEpochs']/4),
        )
    else:
        raise NotImplementedError('Scheduler {} is not implemented'.format(config['lr_scheduler']))


def choose_metric(config):
    metric_scoring = config['metric_scoring']
    if metric_scoring not in ['eer', 'auc', 'acc', 'ap']:
        raise NotImplementedError('metric {} is not implemented'.format(metric_scoring))
    return metric_scoring


def configure_runtime_paths(config):
    """Apply CLI path overrides and reject missing dataset metadata explicitly."""
    if args.dataset_json_folder is not None:
        config['dataset_json_folder'] = str(args.dataset_json_folder.expanduser().resolve())
    if not config.get('dataset_json_folder'):
        parser.error('--dataset-json-folder is required; no dataset metadata directory is configured.')
    config['dataset_json_folder'] = str(Path(config['dataset_json_folder']).expanduser().resolve())

    if args.dataset_root is not None:
        config['dataset_root'] = str(args.dataset_root.expanduser().resolve())

    if args.log_dir is not None:
        config['log_dir'] = str(args.log_dir.expanduser().resolve())
    else:
        log_dir = Path(config.get('log_dir', 'logs')).expanduser()
        config['log_dir'] = str(log_dir if log_dir.is_absolute() else PROJECT_ROOT / log_dir)


def main():
    # parse options and load config
    with args.detector_path.open('r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    with (PROJECT_ROOT / 'config' / 'train_config.yaml').open('r', encoding='utf-8') as f:
        config2 = yaml.safe_load(f)
    config.update(config2)
    configure_runtime_paths(config)
    config['local_rank']=args.local_rank
    if config['dry_run']:
        config['nEpochs'] = 0
        config['save_feat']=False
    # If arguments are provided, they will overwrite the yaml settings
    if args.train_dataset:
        config['train_dataset'] = args.train_dataset
    if args.test_dataset:
        config['test_dataset'] = args.test_dataset
    config['save_ckpt'] = args.save_ckpt
    config['save_feat'] = args.save_feat
    if config['lmdb']:
        config['dataset_json_folder'] = 'preprocessing/dataset_json_v3'
    # create logger
    logger_path = config['log_dir']
    os.makedirs(logger_path, exist_ok=True)
    logger = create_logger(os.path.join(logger_path, 'training.log'))
    logger.info('Save log to {}'.format(logger_path))
    config['ddp']= args.ddp
    # print configuration
    logger.info("--------------- Configuration ---------------")
    params_string = "Parameters: \n"
    for key, value in config.items():
        params_string += "{}: {}".format(key, value) + "\n"
    logger.info(params_string)

    # init seed
    init_seed(config)

    # set cudnn benchmark if needed
    if config['cudnn']:
        cudnn.benchmark = True
    if config['ddp']:
        dist.init_process_group(
            backend='nccl',
            rank=int(os.environ['RANK']),
            world_size=int(os.environ['WORLD_SIZE']),
            timeout=timedelta(minutes=30)
        )
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        config['local_rank'] = local_rank
        torch.cuda.set_device(local_rank)
        logger.addFilter(RankFilter(0))
    # prepare the training data loader
    train_data_loader = prepare_training_data(config)

    # prepare the testing data loader
    test_data_loaders = prepare_testing_data(config)

    # prepare the model (detector)
    model_class = DETECTOR[config['model_name']]
    model = model_class(config)

    # prepare the optimizer(s)
    optimizer_t = None
    use_dual_opt = getattr(model, "_st_alt_enabled", False) and hasattr(model, "get_st_param_groups")
    if use_dual_opt:
        spatial_params, temporal_params, shared_params = model.get_st_param_groups()
        if not spatial_params or not temporal_params:
            use_dual_opt = False
            optimizer = choose_optimizer(model, config)
            scheduler = choose_scheduler(config, optimizer)
        else:
            spatial_group = list(spatial_params) + list(shared_params)
            temporal_group = list(temporal_params) + list(shared_params)
            optimizer = choose_optimizer(model, config, params=spatial_group)
            optimizer_t = choose_optimizer(model, config, params=temporal_group)
            scheduler = None  # skip schedulers for dual-optimizer mode by default
            logger.info(
                "Dual optimizers enabled (spatial=%d params, temporal=%d params, shared=%d params duplicated)",
                len(spatial_group),
                len(temporal_group),
                len(shared_params),
            )
    else:
        optimizer = choose_optimizer(model, config)
        scheduler = choose_scheduler(config, optimizer)

    # prepare the metric
    metric_scoring = choose_metric(config)

    # prepare the trainer
    trainer = Trainer(config, model, optimizer, logger, optimizer_t, scheduler, metric_scoring)

    # start training
    for epoch in range(config['start_epoch'], config['nEpochs'] + 1):
        #log current 'lr' value for single optiimizer case only 
        #if scheduler is not None and optimizer_t is None:
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"Current learning rate at epoch {epoch}: {current_lr:.6e}")
        trainer.model.epoch = epoch
        best_metric = trainer.train_epoch(
                    epoch=epoch,
                    train_data_loader=train_data_loader,
                    test_data_loaders=test_data_loaders,
                )
        if best_metric is not None:
            logger.info(f"===> Epoch[{epoch}] end with testing {metric_scoring}: {parse_metric_for_print(best_metric)}!")
    logger.info("Stop Training on best Testing metric {}".format(parse_metric_for_print(best_metric)))
    # update
    if 'svdd' in config['model_name']:
        model.update_R(epoch)
    if scheduler is not None:
        scheduler.step()

    # close the tensorboard writers
    for writer in trainer.writers.values():
        writer.close()



if __name__ == '__main__':
    main()
