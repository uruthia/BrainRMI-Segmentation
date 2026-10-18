# 🧠 Brain MRI Tumor Segmentation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)

U-Net models with ImageNet-pretrained encoders (ResNet34, EfficientNet-B2) that segment lower-grade gliomas in brain MRI slices, plus Grad-CAM to see where the models look.
This started as a group course project; this repository is its cleaned-up version.

<img width="761" height="256" alt="Project overview" src="https://github.com/user-attachments/assets/3d51314d-5264-48c5-becf-62ff78e9da00" />

## Contents

- [Overview](#overview)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Data](#data)
- [Weights & Biases](#weights--biases)
- [Usage](#usage)
- [Configuration](#configuration)
- [Results](#results)
- [Acknowledgements](#acknowledgements)

## Overview

- **Task**: binary segmentation (tumor / background) of 2-D MRI slices, resized to 128 × 128.
- **Data**: [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation), 110 patients and 3929 slices, with a **patient-level** train / val / test split (no patient in two splits).
- **Models**: U-Net from [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) with a ResNet34 or EfficientNet-B2 encoder.
- **Training**:
  - loss: BCE + Dice;
  - Adam with ReduceLROnPlateau and early stopping;
  - the checkpoint with the best validation loss is kept;
  - a grid search covers optimizers, learning rates and batch sizes;
  - light augmentation: rotation, shift/scale, horizontal flip, brightness/contrast.
- **Metrics**: Dice, IoU and pixel accuracy (from the pixel counts of the whole split), plus slice-level tumor detection accuracy.
- **Interpretability**: Grad-CAM and Grad-CAM + ABS (absolute gradients), on any encoder or decoder layer.
- **Tracking**: Weights & Biases.

## Repository layout

```
├── configs/
│   ├── default.yaml              # every setting, documented
│   ├── experiments/              # the two final models (inherit default.yaml)
│   └── grid_search.yaml          # hyper-parameter grid (32 short runs)
├── data/
│   ├── README.md                 # download instructions, split description
│   ├── raw/kaggle_3m/            # the dataset (not tracked)
│   └── splits/                   # patient-level split CSVs (tracked)
├── src/brain_mri_seg/            # the package: data, models, loss, metrics, training, Grad-CAM, plots
├── scripts/                      # train.py, evaluate.py, gradcam.py, grid_search.py
├── notebooks/                    # 01 data exploration, 02 model evaluation, 03 Grad-CAM
├── models/                       # checkpoints (not tracked)
├── results/                      # figures, metrics, training histories (see results/README.md)
└── tests/                        # pytest suite
```

## Setup

```bash
git clone https://github.com/uruthia/BrainRMI-Segmentation.git
cd BrainRMI-Segmentation
uv venv --python 3.12
uv pip install -e ".[dev]"
source .venv/bin/activate
```

Without [uv](https://docs.astral.sh/uv/), create a virtual or conda environment with Python ≥ 3.10 and run `pip install -e ".[dev]"`.
On a CUDA machine, first install the PyTorch build that matches your driver ([instructions](https://pytorch.org/get-started/locally/)), then the package.
`device: auto` in the config picks CUDA, then Apple Silicon (MPS), then the CPU.

## Data

Download the dataset from Kaggle into `data/raw/`; details are in [data/README.md](data/README.md):

```bash
kaggle datasets download -d mateuszbuda/lgg-mri-segmentation -p data/raw --unzip
```

The split CSVs in `data/splits/` are part of the repository:

| split | patients | slices | tumor slices |
|---|---|---|---|
| train (balanced) | 77 | 1988 | 994 |
| val | 16 | 646 | 206 |
| test | 17 | 523 | 173 |

## Weights & Biases

1. Copy the template and paste your API key (from <https://wandb.ai/authorize>) after `WANDB_API_KEY=`:
   ```bash
   cp .env.example .env
   ```
   `.env` is ignored by git, so the key never ends up in the repository. Running `wandb login` once works too.
2. Runs are logged to the entity and project set in `configs/default.yaml`: **MLteamproject / BrainTumor_segmentation**.
3. Use `--set wandb.mode=offline` to log locally, or `wandb.mode=disabled` to turn logging off. Without a key the code logs offline and prints how to upload the run later (`wandb sync`).

## Usage

```bash
# Train the two final models: best checkpoint -> models/<run_name>.pth, curves -> results/<run_name>/
python scripts/train.py --config configs/experiments/unet_resnet34.yaml
python scripts/train.py --config configs/experiments/unet_efficientnet_b2.yaml

# Test metrics and prediction figures -> results/<run_name>/
python scripts/evaluate.py --config configs/experiments/unet_resnet34.yaml

# Grad-CAM figures -> results/<run_name>/gradcam*/
python scripts/gradcam.py --config configs/experiments/unet_resnet34.yaml
python scripts/gradcam.py --config configs/experiments/unet_resnet34.yaml --set gradcam.use_abs_gradients=true

# Grid search -> results/grid_search/summary.csv
python scripts/grid_search.py --config configs/grid_search.yaml --dry-run   # list the 32 runs
python scripts/grid_search.py --config configs/grid_search.yaml

# Tests
pytest
```

A quick end-to-end check on a few slices: `--set data.limit=64 training.epochs=1 wandb.mode=disabled`.

Notebooks (`jupyter lab notebooks/`):
- **01_data_exploration**: splits, class balance, patient demographics, the three MRI sequences.
- **02_model_evaluation**: test metrics of both models, training curves, predictions, grid-search ranking.
- **03_gradcam**: how Grad-CAM works, and standard vs ABS vs decoder-layer maps for both models.

## Configuration

- All settings are in YAML under `configs/`. [`default.yaml`](configs/default.yaml) lists and documents every option. Experiment files start with `base: ../default.yaml` and only contain what changes.
- Any value can be overridden on the command line, e.g. `--set training.lr=3.0e-4 model.encoder=efficientnet-b2`. Unknown keys raise an error, which catches typos.
- Paths are relative to the repository root, so nothing depends on where the repo lives. To use a dataset stored elsewhere, set `paths.data_root`.
- Each run saves its full config next to its results (`results/<run_name>/config.yaml`) and inside its checkpoint.

## Results

### Patient-level split (this code)

_To be filled in after retraining both models; the numbers come from `results/<run_name>/metrics_test.json`._

| Model | Test Dice | Test IoU | Detection accuracy |
|---|---|---|---|
| U-Net ResNet34 | – | – | – |
| U-Net EfficientNet-B2 | – | – | – |

### Legacy results (original course project)

Kept for reference only. The original notebooks split the **slices** at random, so slices of the same patient were in both the training and the evaluation sets. That makes these scores optimistic. They were also averaged per batch, so they are not comparable with the table above.

| Model | Epoch | Val Dice | Val IoU | Val Accuracy | Train Dice | Train IoU (BG) | Training Time |
|-------|-------|----------|---------|--------------|------------|----------------|---------------|
| EfficientNet-B2 | 35 | 0.8885 | 0.8044 | 0.9980 | 0.7037 | 0.7179 | 14m 9s |
| ResNet34 | 35 | 0.8838 | 0.7967 | 0.9979 | 0.6989 | 0.7190 | 12m 54s |

<img width="947" height="223" alt="Legacy training results" src="https://github.com/user-attachments/assets/e237f7cc-c51f-4730-8ae4-76f172fc3b34" />

Legacy grid search on W&B:

<img width="945" height="442" alt="Legacy grid search" src="https://github.com/user-attachments/assets/0b2a94ad-2a24-4049-bfeb-05aa2d7cea34" />

## Acknowledgements

- Dataset: M. Buda, A. Saha, M. A. Mazurowski, "Association of genomic subtypes of lower-grade gliomas with shape features automatically extracted by a deep learning algorithm", *Computers in Biology and Medicine* 109 (2019). The images come from The Cancer Imaging Archive (TCGA-LGG collection).
- Original group project: [MarchettoFrancesco/BrainTumorSegmentation](https://github.com/MarchettoFrancesco/BrainTumorSegmentation).
