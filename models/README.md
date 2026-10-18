# Models

Checkpoints are not tracked by git or distributed. `scripts/train.py` (or `scripts/reproduce.sh`) writes one per model to `models/<run_name>.pth`: `unet_resnet34.pth` (98 MB) and `unet_efficientnet_b2.pth` (41 MB).

## Content

A checkpoint is a dict that `torch.load(..., weights_only=True)` reads:

- `state_dict`: weights of the epoch with the best validation Dice;
- `config`: the full run config, including the calibrated `postprocess` (threshold, minimum area);
- `epoch`, `metrics`: that epoch and its validation metrics;
- `provenance`: git commit, library versions, device.

`brain_mri_seg.models.load_checkpoint(path)` rebuilds the model from it.
