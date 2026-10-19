# Models

Checkpoints are not tracked by git or distributed. `scripts/train.py` writes one per model to `models/<run_name>.pth`:

- `scripts/reproduce.sh`: the two final models, `unet_resnet34.pth` (98 MB) and `unet_efficientnet_b2.pth` (41 MB);
- `scripts/benchmark.sh`: the trained variants, `unet_resnet34_2p5d`, `unetplusplus_resnet34`, `unet_convnext_tiny`, `attention_unet_resnet34`, `transunet_r50_vit_b16` and `unetr_vit_b16` (about 40–130 MB each). TTA and ensembles reuse the two final checkpoints.

## Content

A checkpoint is a dict that `torch.load(..., weights_only=True)` reads:

- `state_dict`: weights of the epoch with the best validation Dice;
- `config`: the full run config, including the calibrated `postprocess` (threshold, minimum area);
- `epoch`, `metrics`: that epoch and its validation metrics;
- `provenance`: git commit, library versions, device.

`brain_mri_seg.models.load_checkpoint(path)` rebuilds the model from it. Its architecture and input settings (`model.*`, `data.img_size`, `normalize`, `context_slices`) cannot be overridden at evaluation.
