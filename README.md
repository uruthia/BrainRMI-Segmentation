# 🧠 Brain MRI Tumor Segmentation

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-ee4c2c.svg)](https://pytorch.org/)

U-Net models with ImageNet-pretrained encoders (ResNet34, EfficientNet-B2) that segment lower-grade gliomas in brain MRI slices, with Grad-CAM to show where the models look. TTA, ensembles, Attention U-Net, TransUNet and UNETR are benchmarked against them.

<img width="761" height="256" alt="Project overview" src="https://github.com/user-attachments/assets/3d51314d-5264-48c5-becf-62ff78e9da00" />

## Results

Test split: 17 patients, 523 slices, never used for training or for any choice. 95% intervals come from a patient-level bootstrap (1000 resamples).

| Model | Dice | IoU | Tumor-slice Dice | Detection accuracy | Empty slices with false positives |
|---|---|---|---|---|---|
| U-Net ResNet34 | 0.887 (0.862–0.906) | 0.797 (0.758–0.828) | 0.785 (0.720–0.831) | 96.6% (95.0%–98.1%) | 0.9% (0.0%–1.9%) |
| U-Net EfficientNet-B2 | 0.901 (0.865–0.917) | 0.819 (0.762–0.847) | 0.769 (0.675–0.833) | 95.4% (93.0%–97.7%) | 1.1% (0.0%–2.7%) |

- **Dice**, **IoU**: from the pixel counts of the whole split, so large tumors weigh more.
- **Tumor-slice Dice**: mean Dice of the slices that contain tumor, so every slice weighs the same.
- **Detection accuracy**: share of slices where "tumor predicted" matches "tumor in the mask".
- Post-processing (threshold, minimum area) chosen on the validation split: U-Net ResNet34 p > 0.3, components ≥ 64 px; U-Net EfficientNet-B2 p > 0.3, components ≥ 256 px.

Per-patient scores: `results/<model>/per_patient_test.csv`. Full report: `results/<model>/metrics_test.json`. These two folders also hold the training history, calibration, prediction and Grad-CAM figures.

## Improvements tested

Same split, one training run each. The U-Nets use the default recipe; Attention U-Net, TransUNet and UNETR use the hyper-parameters of their Optuna search (`configs/experiments/<run>_tuned.yaml`, 30 trials each, validation Dice). ΔDice is the difference to U-Net ResNet34 on the same 17 test patients, with a 95% **paired** patient-level bootstrap interval: an interval that contains 0 means the difference is within noise.

| Variant | Dice | ΔDice vs ResNet34 (95% CI) | Tumor-slice Dice | Verdict |
|---|---|---|---|---|
| U-Net ResNet34 (baseline) | 0.887 | – | 0.785 | – |
| U-Net EfficientNet-B2 | 0.901 | +0.014 (−0.007, +0.030) | 0.769 | within noise |
| ResNet34 + flip TTA | 0.895 | +0.008 (−0.000, +0.014) | 0.791 | within noise (borderline) |
| **ResNet34 + EfficientNet-B2 ensemble, flip TTA** | **0.905** | **+0.018 (+0.003, +0.028)** | 0.791 | **better** |
| Attention U-Net ResNet34 (tuned) | 0.869 | −0.018 (−0.066, +0.013) | 0.777 | within noise |
| TransUNet R50-ViT-B/16 (tuned) | 0.890 | +0.003 (−0.040, +0.036) | 0.805 | within noise |
| UNETR ViT-B/16 (tuned) | 0.873 | −0.014 (−0.039, +0.007) | 0.766 | within noise |
| FLAIR threshold, z-score (no DL) | 0.517 | −0.370 (−0.495, −0.291) | 0.518 | worse |

- Only the two-encoder TTA ensemble is clearly better; flip TTA alone gives a small, consistent gain that just touches 0.
- TransUNet has the best tumor-slice Dice and detection accuracy (96.9%) but is within noise of the baseline. The tuned models flag more empty slices (2.0–2.6% against 0.9%).
- The same Optuna search did not improve the two U-Nets (Dice 0.879 for ResNet34, 0.897 for EfficientNet-B2), so they are left out of the tables.
- Retraining the same model moves Dice by about ±0.01, so single runs cannot separate small differences.
- TTA and ensembles reuse the trained checkpoints; their threshold and minimum area are calibrated again on the validation split.
- The non-deep-learning baseline shows what the networks add: −0.37 Dice, worse in all 17 patients, and tumor flagged on 29% of the tumor-free slices. Its main errors are the bright scalp where the rough brain mask leaks into it, and tumors that are not hyperintense on FLAIR.
- Significance tests (`scripts/stat_tests.py`, one score per patient, 17 patients) over the baseline, EfficientNet-B2, the three tuned models and the threshold baseline: the Friedman test is significant (p < 0.001 for patient Dice and tumor-slice Dice). On the Nemenyi average ranks (critical difference 1.83 with 6 runs), the networks form one group (TransUNet first: 2.41 Dice, 2.12 tumor-slice Dice; UNETR last of them: 3.94, 3.94) and the threshold is last (5.94, 5.71); on tumor-slice Dice it is not separated from UNETR. With Wilcoxon + Holm on patient Dice (15 pairs), TransUNet still beats UNETR (+0.038, p = 0.011, better in 15 of 17 patients); against the U-Net ResNet34 baseline only the threshold differs (p < 0.001). Adding the weak baseline widens the critical difference (it was 1.48 over the five networks), so the Nemenyi test no longer separates TransUNet from UNETR. With 17 patients the power is low: "not significant" does not mean "equal". Full tables: `results/benchmark/stat_tests.md`; critical-difference diagrams: `results/benchmark/cd_dice.pdf`, `cd_tumor_dice.pdf`.
- Reproduce with `scripts/benchmark.sh` (default recipes; the three transformer and attention models take several hours on an Apple M-series GPU). Tuned models: `scripts/train.py` and `scripts/evaluate.py` with `configs/experiments/<run>_tuned.yaml` and `--set paths.results_dir=results/benchmark`. Paired comparison of the baseline, EfficientNet-B2 and the tuned models: `results/benchmark/comparison.md`; per-run reports: `results/benchmark/<run>/` (metrics and per-slice counts; trained variants also their history and curves, TTA and ensembles their re-calibration).

## Quick start

```bash
git clone https://github.com/uruthia/BrainRMI-Segmentation.git
cd BrainRMI-Segmentation
uv sync --extra dev && source .venv/bin/activate     # exact versions from uv.lock
kaggle datasets download -d mateuszbuda/lgg-mri-segmentation -p data/raw --unzip
python scripts/check_data.py
```

Then reproduce everything (checkpoints are not distributed):

```bash
scripts/reproduce.sh            # train, calibrate, evaluate and Grad-CAM both models (~1 h on an Apple M-series GPU)
```

Without [uv](https://docs.astral.sh/uv/): Python 3.12 and `pip install -e ".[dev]"` (versions not pinned). On CUDA, install the matching PyTorch build first. Data details and license: [data/README.md](data/README.md).

## Method

- **Data**: [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation), 110 patients, 3929 slices of 256 × 256 px, split by patient (77 / 16 / 17). The training split is balanced between tumor and non-tumor slices.
- **Input**: native 256 px, normalised with the ImageNet mean and std of the encoder. Training augmentation: rotation, shift/scale, horizontal flip, brightness/contrast.
- **Model**: U-Net from [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch), ResNet34 or EfficientNet-B2 encoder.
- **Other architectures** (`src/brain_mri_seg/custom_models.py`, `model.arch`):
  - Attention U-Net: the ResNet34 U-Net with attention gates on the skips (Oktay et al. 2018).
  - TransUNet: R50-ViT-B/16 hybrid encoder (Chen et al. 2021).
  - UNETR: plain ViT-B/16 encoder in 2D (Hatamizadeh et al. 2022).
  - Both ViTs use ImageNet-21k weights from timm, mean/std 0.5, and train with AdamW, warm-up and gradient clipping (`configs/experiments/_vit.yaml`).
- **Loss**: BCE + soft Dice computed over the whole batch, so tumor-free slices still give a signal.
- **Training**: Adam (lr 1e-4, batch 16), ReduceLROnPlateau and early stopping; the kept epoch has the best validation Dice.
- **Post-processing**: pixels above a probability threshold, then connected components below a minimum area are removed. Both are chosen on the validation split and stored in the checkpoint.
- **Threshold baseline** (no deep learning, `src/brain_mri_seg/baselines.py`): FLAIR only, as the lesions are hyperintense there. The images are not skull-stripped, so each slice gets a rough brain mask: pixels above 10% of the patient's brightest voxel, eroded, largest component, grown back, holes filled. It marks the pixels whose FLAIR z-score over the patient's brain is above k. k and the minimum area are chosen on the validation split (k = 0.8, min area 512 px). There is no standard k for gliomas: white-matter-lesion work uses 1.4–4 SD of normal white matter, and Otsu on BraTS FLAIR reaches Dice ≈ 0.44 ([François & Tinarrage](https://arxiv.org/abs/2401.01160)). For reference, [Buda et al. 2019](https://arxiv.org/abs/1906.03720) report 82% mean Dice with a U-Net on this dataset.
- **Grad-CAM**: standard and "+ ABS" (absolute gradients) on any encoder or decoder layer; see [notebooks/03_gradcam.ipynb](notebooks/03_gradcam.ipynb).

## Usage

```bash
python scripts/train.py --config configs/experiments/unet_resnet34.yaml          # -> models/, results/<run>/
python scripts/evaluate.py --config configs/experiments/unet_resnet34.yaml       # test metrics and figures
python scripts/gradcam.py --config configs/experiments/unet_resnet34.yaml --set gradcam.use_abs_gradients=true
python scripts/optuna_search.py --config configs/optuna_search.yaml --experiment configs/experiments/unetr_vit_b16.yaml   # Optuna search on one model (resumable), best values -> configs/experiments/<run>_tuned.yaml
python scripts/ensemble.py --checkpoints models/unet_resnet34.pth --tta --name unet_resnet34_tta   # flip TTA / ensembles
python scripts/threshold_baseline.py --config configs/experiments/threshold_zscore.yaml   # non-DL FLAIR threshold baseline
python scripts/compare.py --baseline unet_resnet34 --runs unet_resnet34_tta --set paths.results_dir=results/benchmark   # paired bootstrap vs a baseline
python scripts/stat_tests.py --baseline unet_resnet34 --runs unet_resnet34_tta ensemble_r34_b2_tta --set paths.results_dir=results/benchmark   # Friedman + CD diagram, Wilcoxon / permutation tests per patient
scripts/benchmark.sh                                                              # the improvements table above
pytest
```

- Every setting is in [configs/default.yaml](configs/default.yaml); experiment files only list what changes.
- Override any value with `--set key=value`, e.g. `--set training.lr=3.0e-4 device=cpu`. Unknown keys, on the command line or in a YAML file, are an error.
- Evaluation, ensembles and Grad-CAM take the architecture and input settings from the checkpoint; overriding them there is an error.
- Quick end-to-end check: `--set data.limit=64 training.epochs=1 wandb.mode=disabled`.
- Notebooks: [01](notebooks/01_data_exploration.ipynb) data, [02](notebooks/02_model_evaluation.ipynb) evaluation, [03](notebooks/03_gradcam.ipynb) Grad-CAM.

## Weights & Biases

Runs log to W&B project `BrainTumor_segmentation` under your default entity. Copy `.env.example` to `.env` (ignored by git) and fill in `WANDB_API_KEY`, or run `wandb login`. Without a key, runs are logged offline (`wandb sync` uploads them later); `--set wandb.mode=disabled` turns logging off.

Runs are grouped by model family (`model.arch`: `Unet`, `AttentionUnet`, `TransUNet`, `UNETR`). Inside a group, the final runs have job type `train`, and the Optuna trials have job type `optuna` and the `optuna` tag. Set `wandb.group` to override the group.

## Reproducibility

- `uv.lock` pins every package; `data/splits/` holds the reference split, checked by `scripts/check_data.py`.
- Seeds are fixed. GPU kernels (CUDA, MPS) are not fully deterministic, so a retrained model can differ by about ±0.01 Dice.
- Every checkpoint and report records the git commit, library versions and device (`provenance`).
- `scripts/optuna_search.py` (TPE + median pruner, objective = best validation Dice, test split untouched) searches lr, batch size, optimizer, weight decay, Dice-loss weight, rotation and scheduler patience with short trials (15 epochs, gradient clipping 1.0). Best values -> `configs/experiments/<run>_tuned.yaml`. It tunes one model at a time (`--experiment`, default U-Net ResNet34) with the same space and budget for every model; each model has its own study in `results/optuna/<run>/`. Results of the tuned models: [Improvements tested](#improvements-tested).

## Repository layout

```
configs/              default.yaml, experiments/ (final models, benchmark variants, _vit.yaml shared ViT recipe), optuna_search.yaml
data/                 README (download, license), splits/ (tracked), raw/ (dataset, not tracked)
models/               checkpoints (not tracked), README
notebooks/            01 data, 02 evaluation, 03 Grad-CAM
results/              eda/ figures; <run>/ the two final models; benchmark/ every compared run; optuna/<run>/ Optuna searches
scripts/              train, evaluate, gradcam, ensemble, threshold_baseline, compare, stat_tests, optuna_search, check_data, make_splits, reproduce.sh, benchmark.sh
src/brain_mri_seg/    the package: config, data, models, training, evaluation, metrics, compare, stats, search, baselines, gradcam, ...
tests/                pytest suite
```

## Legacy results

The original course project split slices at random, so slices of the same patient were in both training and evaluation, and it averaged metrics per batch. Its scores (val Dice 0.889 for EfficientNet-B2, 0.884 for ResNet34) are therefore optimistic and not comparable with the table above.

## Acknowledgements

- Dataset: M. Buda, A. Saha, M. A. Mazurowski, *Computers in Biology and Medicine* 109 (2019), from the TCGA-LGG collection of The Cancer Imaging Archive. License CC BY-NC-SA 4.0, see [data/README.md](data/README.md).
- Started as a group course project: [MarchettoFrancesco/BrainTumorSegmentation](https://github.com/MarchettoFrancesco/BrainTumorSegmentation).
