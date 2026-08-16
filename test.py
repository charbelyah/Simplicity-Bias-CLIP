"""
eval pretained model.
"""
import os
from pathlib import Path
import numpy as np
from os.path import join
import cv2
import random
import datetime
import time
import yaml
import pickle
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import itertools
from tqdm import tqdm
from copy import deepcopy
from PIL import Image as pil_image
from metrics.utils import get_test_metrics
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import torch.utils.data
import torch.optim as optim

from dataset.abstract_dataset import DeepfakeAbstractBaseDataset

from trainer.trainer import Trainer
from detectors import DETECTOR
from metrics.base_metrics_class import Recorder
from collections import defaultdict

import argparse
from logger import create_logger

PROJECT_ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description='Evaluate the Simplicity-Bias-aware CLIP detector.')
parser.add_argument('--detector_path', type=Path,
                    default=PROJECT_ROOT / 'config' / 'detector' / 'clip.yaml',
                    help='path to the detector YAML file')
parser.add_argument('--dataset-json-folder', '--dataset_json_folder', dest='dataset_json_folder', type=Path,
                    help='directory containing one <dataset>.json metadata file per dataset')
parser.add_argument('--dataset-root', '--dataset_root', dest='dataset_root', type=Path,
                    help='optional base directory for relative image paths in dataset metadata')
parser.add_argument("--test_dataset", nargs="+")
parser.add_argument('--weights_path', type=Path,
                    help='checkpoint to evaluate')
parser.add_argument("--visualize_tsne", action="store_true",
                    help="Enable global t-SNE visualization of all datasets' features")
parser.add_argument("--cost_analysis", action="store_true",
                    help="Compute FLOPs and inference speed on the first test dataset")
parser.add_argument("--cost_batches", type=int, default=20,
                    help="Number of batches to time for inference speed")
parser.add_argument("--cost_warmup", type=int, default=5,
                    help="Number of warmup batches before timing")
#parser.add_argument("--lmdb", action='store_true', default=False)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# on_2060 = "2060" in torch.cuda.get_device_name()
def init_seed(config):
    if config['manualSeed'] is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    torch.manual_seed(config['manualSeed'])
    if config['cuda']:
        torch.cuda.manual_seed_all(config['manualSeed'])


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
                drop_last=False
            )
        return test_data_loader

    test_data_loaders = {}
    for one_test_name in config['test_dataset']:
        test_data_loaders[one_test_name] = get_test_data_loader(config, one_test_name)
    return test_data_loaders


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


def test_one_dataset(model, data_loader):
    prediction_lists = []
    feature_lists = []
    label_lists = []
    for i, data_dict in tqdm(enumerate(data_loader), total=len(data_loader)):
        # get data
        data, label, mask, landmark = \
        data_dict['image'], data_dict['label'], data_dict['mask'], data_dict['landmark']
        label = torch.where(data_dict['label'] != 0, 1, 0)
        # move data to GPU
        data_dict['image'], data_dict['label'] = data.to(device), label.to(device)
        if mask is not None:
            data_dict['mask'] = mask.to(device)
        if landmark is not None:
            data_dict['landmark'] = landmark.to(device)

        # model forward without considering gradient computation
        # print(data_dict['image'])
        predictions = inference(model, data_dict)
        label_lists += list(data_dict['label'].cpu().detach().numpy())
        prediction_lists += list(predictions['prob'].cpu().detach().numpy())
        feature_lists += list(predictions['feat'].cpu().detach().numpy())
    
    return np.array(prediction_lists), np.array(label_lists),np.array(feature_lists)
    
def test_epoch(model, test_data_loaders):
    # set model to eval mode
    model.eval()

    # define test recorder
    metrics_all_datasets = {}

    # testing for all test data
    keys = test_data_loaders.keys()
    for key in keys:
        data_dict = test_data_loaders[key].dataset.data_dict
        # compute loss for each dataset
        predictions_nps, label_nps,feat_nps = test_one_dataset(model, test_data_loaders[key])
        
        # compute metric for each dataset
        metric_one_dataset = get_test_metrics(y_pred=predictions_nps, y_true=label_nps,
                                              img_names=data_dict['image'])
        metrics_all_datasets[key] = metric_one_dataset
        
        # info for each dataset
        tqdm.write(f"dataset: {key}")
        for k, v in metric_one_dataset.items():
            tqdm.write(f"{k}: {v}")

    return metrics_all_datasets

@torch.no_grad()
def inference(model, data_dict):
    predictions = model(data_dict, inference=True)
    return predictions

def run_cost_analysis(model, data_loader, device, warmup=5, num_batches=20):
    """
    Estimate compute cost: FLOPs (if `thop` is available) and inference speed.

    FLOPs are computed on a single batch. Speed is averaged over `num_batches`.
    """
    model.eval()
    batch_iter = iter(data_loader)
    try:
        data_dict = next(batch_iter)
    except StopIteration:
        print("[Cost] Empty data loader; skipping cost analysis.")
        return None

    data, label, mask, landmark = (
        data_dict['image'], data_dict['label'], data_dict['mask'], data_dict['landmark']
    )
    label = torch.where(data_dict['label'] != 0, 1, 0)
    data_dict['image'], data_dict['label'] = data.to(device), label.to(device)
    if mask is not None:
        data_dict['mask'] = mask.to(device)
    if landmark is not None:
        data_dict['landmark'] = landmark.to(device)

    # ---- Inference speed ----
    if device.type == "cuda":
        torch.cuda.synchronize()
    with torch.no_grad():
        # Warmup
        for _ in range(max(warmup, 0)):
            _ = model(data_dict, inference=True)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.time()
        steps = 0
        for _ in range(max(num_batches, 1)):
            _ = model(data_dict, inference=True)
            steps += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - start

    batch_size = data_dict['image'].shape[0]
    imgs_per_sec = (steps * batch_size) / max(elapsed, 1e-9)
    ms_per_batch = (elapsed / max(steps, 1)) * 1000.0

    print("[Cost] Inference speed: {:.2f} ms/batch, {:.2f} samples/sec".format(
        ms_per_batch, imgs_per_sec
    ))

    # ---- FLOPs (optional) ----
    flops = None
    params = None
    try:
        from thop import profile as thop_profile

        class _ForwardWrapper(nn.Module):
            def __init__(self, wrapped_model):
                super().__init__()
                self.wrapped_model = wrapped_model

            def forward(self, sample_dict):
                out = self.wrapped_model(sample_dict, inference=True)
                return out['cls']

        wrapper = _ForwardWrapper(model).to(device)
        flops, params = thop_profile(wrapper, inputs=(data_dict,), verbose=False)
    except Exception as exc:
        print(f"[Cost] FLOPs not available (install `thop` to enable): {exc}")

    if flops is not None and params is not None:
        print("[Cost] FLOPs: {:.2f} GFLOPs, Params: {:.2f} M".format(
            flops / 1e9, params / 1e6
        ))
    return {
        "flops": flops,
        "params": params,
        "ms_per_batch": ms_per_batch,
        "samples_per_sec": imgs_per_sec,
    }
@torch.no_grad()
def collect_features_from_all(model, test_data_loaders):
    """
    Run inference on all test datasets and collect features + labels + dataset names.
    Returns a dict: {dataset_name: (features, labels)}
    """
    model.eval()
    all_data = {}
    for dataset_name, loader in test_data_loaders.items():
        print(f"[Collect] Extracting features from {dataset_name}...")
        preds, labels, feats = test_one_dataset(model, loader)
        all_data[dataset_name] = (feats, labels)
    return all_data


# === Helper: Visualize all datasets together ===
import numpy as np
import matplotlib.pyplot as plt
import itertools
from sklearn.manifold import TSNE
import seaborn as sns

def visualize_all_datasets_tsne(all_data, n_samples_per_dataset=1000):
    """
    Create a t-SNE visualization where each dataset gets 2 colors:
    - one for real samples (only one per shared domain)
    - one for fake samples (all shown)
    
    all_data: dict { dataset_name: (features, labels) }
               labels: 0 = real, 1 = fake
               
    Example dataset_name: "fsgan_ff", "faceswap_ff", "fsgan_celebdf", etc.
    Datasets that share the same suffix (after '_') share the same real domain.
    """
    combined_features, combined_labels, combined_domains = [], [], []
    seen_real_domains = set()  # track domains we've already added real samples for

    for dataset_name, (feats, labels) in all_data.items():
        # Derive domain name (text after underscore, e.g. "_ff").
        parts = dataset_name.split("_")
        domain = parts[-1] if len(parts) > 1 else dataset_name
        # Treat all FaceForensics-style names (FF-*) as the same ff domain.
        if dataset_name.startswith("FF-"):
            domain = "ff"
             


        # Subsample if too large
        if len(feats) > n_samples_per_dataset:
            idx = np.random.choice(len(feats), n_samples_per_dataset, replace=False)
            feats, labels = feats[idx], labels[idx]

        # Split real/fake
        mask_real = labels == 0
        mask_fake = labels == 1

        # Add fake samples always
        if mask_fake.sum() > 0:
            combined_features.append(feats[mask_fake])
            combined_labels.append(labels[mask_fake])
            combined_domains.extend([dataset_name] * mask_fake.sum())

        # Add real samples only if this domain not yet added
        if mask_real.sum() > 0 and domain not in seen_real_domains:
            combined_features.append(feats[mask_real])
            combined_labels.append(labels[mask_real])
            combined_domains.extend([domain + "_REAL"] * mask_real.sum())
            seen_real_domains.add(domain)

    # Concatenate all collected samples
    combined_features = np.concatenate(combined_features, axis=0)
    combined_labels = np.concatenate(combined_labels, axis=0)
    combined_domains = np.array(combined_domains)

    print(f"[t-SNE] Running on {len(combined_features)} total samples "
          f"from {len(all_data)} datasets (unique real domains: {len(seen_real_domains)})")

    # Run t-SNE
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    emb = tsne.fit_transform(combined_features)

    # Define high-contrast palette (each dataset/domain gets its color)
    unique_domains = sorted(set(combined_domains))
    palette = sns.color_palette("bright", n_colors=max(len(unique_domains), 3))
    base_colors = itertools.cycle(palette)
    dataset_colors = {name: next(base_colors) for name in unique_domains}

    # CVPR-style readable typography and vector export settings.
    plt.style.use("seaborn-v0_8-paper")
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 14,
        "axes.titlesize": 22,
        "legend.fontsize": 14,
        "axes.linewidth": 1.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)

    for domain_name in unique_domains:
        color = dataset_colors[domain_name]
        mask_ds = combined_domains == domain_name

        if "_REAL" in domain_name:
            label = f"{domain_name.replace('_REAL', '')} (Real)"
            ax.scatter(
                emb[mask_ds, 0],
                emb[mask_ds, 1],
                color=color,
                alpha=0.6,
                label=label,
                s=60,
                edgecolors="white",
                linewidths=0.35,
            )
        else:
            label = f"{domain_name} (Fake)"
            ax.scatter(
                emb[mask_ds, 0],
                emb[mask_ds, 1],
                color=np.clip(np.array(color) * 0.8, 0, 1),
                alpha=0.6,
                label=label,
                s=60,
                edgecolors="white",
                linewidths=0.35,
            )

    # ax.set_title(
    #     "t-SNE Visualization of Features Across Datasets\n",
    #     fontsize=22,
    #     fontweight='semibold'
    # )
    # Standard t-SNE presentation: hide tick labels but keep axis frame.
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("CLIP + Adapater (w/o SIFER)", fontsize=16, labelpad=10)
    ax.set_ylabel("")
    ax.grid(True, alpha=0.2, linewidth=0.6)
    ax.legend(
        markerscale=2.2,
        fontsize=14,
        frameon=True,
        framealpha=1.0,
        facecolor='white',
        edgecolor='0.6',
        loc='lower right',
        borderaxespad=0.6,
        handletextpad=0.5,
        labelspacing=0.4
    )
    ## add datset name variable if you want to save with dataset name
    save_path = f"tsne_datasets_{dataset_name}.pdf"  
    plt.savefig(save_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[t-SNE] Saved visualization to {save_path}")

def main():
    # parse options and load config
    with args.detector_path.open('r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    with (PROJECT_ROOT / 'config' / 'test_config.yaml').open('r', encoding='utf-8') as f:
        config2 = yaml.safe_load(f)
    config.update(config2)
    configure_runtime_paths(config)
    # If arguments are provided, they will overwrite the yaml settings
    if args.test_dataset:
        config['test_dataset'] = args.test_dataset
    weights_path = args.weights_path
    if weights_path is not None:
        config['weights_path'] = str(weights_path.expanduser().resolve())
        weights_path = config['weights_path']
    
    # init seed
    init_seed(config)
    if config.get('ens',False):
        weights_path=False
        print("skipped loading weight")


# set cudnn benchmark if needed
    if config['cudnn']:
        cudnn.benchmark = True

    # prepare the testing data loader
    test_data_loaders = prepare_testing_data(config)
    
    # prepare the model (detector)
    model_class = DETECTOR[config['model_name']]
    model = model_class(config).to(device)
    epoch = 0
    # weights_path= None
    if weights_path:
        try:
            epoch = int(weights_path.split('/')[-1].split('.')[0].split('_')[2])
        except:
            epoch = 0
        ckpt = torch.load(weights_path, map_location=device)
        if 'state_dict' in ckpt:
            ckpt = ckpt['state_dict']
        model_keys = set(model.state_dict().keys())
        ckpt_keys = set(ckpt.keys())

        # print("Missing:", model_keys - ckpt_keys)
        # print("Unexpected:", ckpt_keys - model_keys)

        # # new_weights = {}
        # # for key, value in ckpt.items():
        # #     print(key)
        # #     new_key = key.replace('module.', '')  # 删除module前缀
        # #     if 'base_model.' in new_key:
        # #         new_key = new_key.replace('base_model.', 'backbone.')
        # #     if 'classifier.' in new_key:
        # #         new_key = new_key.replace('classifier.', 'head.')
        # #     new_weights[new_key] = value
        # new_weights = {}
        # for key, value in ckpt.items():
        #     new_key = key.replace('module.backbone.', 'backbone.')  # 删除module前缀
        #     if 'model.' in new_key:
        #         new_key = new_key.replace('model.encoder', 'backbone.encoder')
        #         new_key = new_key.replace('model.s_', 'backbone.s_')
        #         new_key = new_key.replace('model.a_', 'backbone.a_')
        #         new_key = new_key.replace('model.t_', 'backbone.t_')
        #     if 'classifier.' in new_key:
        #         new_key = new_key.replace('classifier.', 'head.')
        #     new_weights[new_key] = value
        # new_weights = {}
        # for key, value in ckpt.items():
        #     new_key = key.replace('module.', '')  # 删除module前缀
        #     #new_key = 'backbone.' + new_key  # 删除module前缀
        #   #  if 'base_model.' in new_key:
        #   #      new_key = new_key.replace('base_model.', 'backbone.')
        #   #  if 'classifier.' in new_key:
        #   #      new_key = new_key.replace('classifier.', 'head.')
        #     new_weights[new_key] = value
        new_weights = {}

        for key, value in ckpt.items():
            new_key = key

            # remove DataParallel
            if new_key.startswith("module."):
                new_key = new_key.replace("module.", "", 1)

            # normalize encoder prefix
            if new_key.startswith("model.encoder."):
                new_key = new_key.replace("model.encoder.", "backbone.encoder.", 1)
            elif new_key.startswith("encoder."):
                new_key = "backbone." + new_key

            new_weights[new_key] = value
        

        model.load_state_dict(new_weights, strict=False)
        print('===> Load checkpoint done!')
    else:
        print('Fail to load the pre-trained weights')
    
    # start testing
    best_metric = test_epoch(model, test_data_loaders)
    print('===> Test Done!')
    if args.cost_analysis:
        first_key = list(test_data_loaders.keys())[0]
        print(f"[Cost] Running cost analysis on dataset: {first_key}")
        run_cost_analysis(
            model,
            test_data_loaders[first_key],
            device,
            warmup=args.cost_warmup,
            num_batches=args.cost_batches,
        )
        # === Optional t-SNE visualization across all datasets ===
    if args.visualize_tsne:
        all_data = collect_features_from_all(model, test_data_loaders)
        visualize_all_datasets_tsne(all_data)

if __name__ == '__main__':
    main()
