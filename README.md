# Generalizable Deepfake Detection via Simplicity-Bias-Aware CLIP Adaptation

[Paper](https://link.springer.com/content/pdf/10.1007/978-3-032-31438-3_38) | [Checkpoints](CHECKPOINT_URL)

The paper has been accepted as an ICPR 2026 Oral presentation.

## ⏳ Quick Start: Inference Only

### 1. Set up dependencies

Create and activate a Python 3.10 Conda environment:

```bash
conda create -n simplicity-bias-clip python=3.10 -y
conda activate simplicity-bias-clip
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### 2. Run benchmark inference

Evaluate a checkpoint on one or more configured datasets:

```bash
./scripts/test.sh /path/to/dataset_json /path/to/checkpoint.pth \
  --test_dataset Celeb-DF-v2 FaceShifter DeeperForensics-1.0
```

The equivalent direct command is:

```bash
python test.py \
  --detector_path config/detector/clip.yaml \
  --dataset-json-folder /path/to/dataset_json \
  --weights_path /path/to/checkpoint.pth \
  --test_dataset Celeb-DF-v2
```

## 💻 Datasets and Benchmark Acknowledgement

This project is built on top of
[DeepfakeBench](https://github.com/SCLBD/DeepfakeBench). Please refer to its
repository for dataset download, preprocessing, and benchmark details.

## 🚀 Training

### Single GPU

```bash
./scripts/train.sh /path/to/dataset_json \
  --train_dataset FaceForensics++ \
  --test_dataset Celeb-DF-v2 FaceShifter DeeperForensics-1.0
```

### Multiple GPUs

Use `torchrun` and set the process count for the available GPUs:

```bash
torchrun --nproc_per_node=4 train.py \
  --ddp \
  --dataset-json-folder /path/to/dataset_json \
  --train_dataset FaceForensics++ \
  --test_dataset Celeb-DF-v2 FaceShifter DeeperForensics-1.0
```

## Cite This Work

```bibtex
@inproceedings{yahchouchi2026generalizable,
  title={Generalizable deepfake detection via simplicity-bias-aware clip adaptation},
  author={Yahchouchi, Charbel and Roggero, Noemi and Saroul, Laurent and Dantcheva, Antitza},
  booktitle={International Conference on Pattern Recognition},
  pages={573--588},
  year={2026},
  organization={Springer}
}
```
