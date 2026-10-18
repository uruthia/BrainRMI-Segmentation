#!/usr/bin/env bash
# Reproduce the reported results: data check, then training (with calibration), test
# evaluation and Grad-CAM figures for both models.
#
#   scripts/reproduce.sh                      # W&B online if a key is set, offline otherwise
#   scripts/reproduce.sh wandb.mode=disabled  # any extra KEY=VALUE is passed to every step
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/check_data.py
for experiment in unet_resnet34 unet_efficientnet_b2; do
    config="configs/experiments/${experiment}.yaml"
    python scripts/train.py --config "$config" --set "$@"
    python scripts/evaluate.py --config "$config" --set "$@"
    python scripts/gradcam.py --config "$config" --set "$@"
    python scripts/gradcam.py --config "$config" --set gradcam.use_abs_gradients=true "$@"
done
