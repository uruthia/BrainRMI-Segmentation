# Models

`scripts/train.py` writes one checkpoint per run to `models/<run_name>.pth`, for example `unet_resnet34.pth` (about 98 MB) and `unet_efficientnet_b2.pth` (about 41 MB).
Checkpoints are ignored by git.

Each file holds:
- the weights of the epoch with the lowest validation loss;
- the full config of the run, so a checkpoint is enough to rebuild the model;
- the epoch and its validation metrics.

```bash
python scripts/evaluate.py --checkpoint models/unet_resnet34.pth
python scripts/gradcam.py --checkpoint models/unet_resnet34.pth
```



