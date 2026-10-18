# Models

Checkpoints are not tracked by git. Get them in one of two ways:

```bash
python scripts/download_weights.py                                   # from the v1.0 GitHub release
python scripts/train.py --config configs/experiments/unet_resnet34.yaml   # or train them
```

| file | size | sha256 |
|---|---|---|
| `unet_resnet34.pth` | 98 MB | `c2e80d27f3ec1cc2eb523c2d9a7e559cf384e805781065de24a5b69696ebb4b5` |
| `unet_efficientnet_b2.pth` | 41 MB | `9452310bfa14c30d4efe519b14996003a1f5514d945c6667e1bbc849de124a57` |

## Content

A checkpoint is a dict that `torch.load(..., weights_only=True)` reads:

- `state_dict`: weights of the epoch with the best validation Dice;
- `config`: the full run config, including the calibrated `postprocess` (threshold, minimum area);
- `epoch`, `metrics`: that epoch and its validation metrics;
- `provenance`: git commit, library versions, device.

`brain_mri_seg.models.load_checkpoint(path)` rebuilds the model from it.

## Publishing a release

```bash
shasum -a 256 models/*.pth        # copy the hashes into WEIGHTS in scripts/download_weights.py and the table above
gh release create v1.0 models/unet_resnet34.pth models/unet_efficientnet_b2.pth \
    --title "v1.0" --notes "Trained U-Net checkpoints (see README, Results)."
```
