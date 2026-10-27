#!/usr/bin/env bash
# Cheap improvements vs the U-Net ResNet34 baseline, on the fixed split. Needs the two
# reference checkpoints (scripts/reproduce.sh). Outputs -> results/benchmark/<run>/ and
# results/benchmark/comparison.{csv,md,json} and stat_tests.{csv,md}; checkpoints -> models/<run>.pth.
#
#   scripts/benchmark.sh                      # any extra KEY=VALUE is passed to every step
set -euo pipefail
cd "$(dirname "$0")/.."

common=(paths.results_dir=results/benchmark evaluation.n_prediction_samples=0 wandb.mode=disabled "$@")

# reference models (scripts/reproduce.sh): per-slice counts for the paired comparison (same checkpoints, same numbers)
for experiment in unet_resnet34 unet_efficientnet_b2; do
    python scripts/evaluate.py --config "configs/experiments/${experiment}.yaml" --set "${common[@]}"
done

# inference only: flip TTA, and the TTA ensemble of the two encoders
python scripts/ensemble.py --checkpoints models/unet_resnet34.pth --tta --name unet_resnet34_tta --set "${common[@]}"
python scripts/ensemble.py --checkpoints models/unet_resnet34.pth models/unet_efficientnet_b2.pth --tta \
    --name ensemble_r34_b2_tta --set "${common[@]}"

# new trainings
trained=(attention_unet_resnet34 transunet_r50_vit_b16 unetr_vit_b16)
for experiment in "${trained[@]}"; do
    config="configs/experiments/${experiment}.yaml"
    python scripts/train.py --config "$config" --set "${common[@]}"
    python scripts/evaluate.py --config "$config" --set "${common[@]}"
done

# non-deep-learning baseline: FLAIR z-score threshold, calibrated on val
baselines=(threshold_zscore)
for experiment in "${baselines[@]}"; do
    python scripts/threshold_baseline.py --config "configs/experiments/${experiment}.yaml" --set "${common[@]}"
done

# every run against the baseline
runs=(unet_efficientnet_b2 unet_resnet34_tta ensemble_r34_b2_tta "${trained[@]}" "${baselines[@]}")
python scripts/compare.py --baseline unet_resnet34 --set "${common[@]}" --runs "${runs[@]}"
python scripts/stat_tests.py --baseline unet_resnet34 --all-pairs --set "${common[@]}" --runs "${runs[@]}"
