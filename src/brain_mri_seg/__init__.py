"""Brain MRI tumor segmentation (LGG dataset): U-Net variants, Attention U-Net, TransUNet and UNETR, with Grad-CAM.

Modules: config (YAML configs), data, models / custom_models, losses, training, evaluation, calibration, metrics,
results (output folders, per-slice tables), compare / stats (paired comparison of runs), search (Optuna),
gradcam, visualization / eda (figures), tracking (provenance, W&B), utils (seeds, device), cli (scripts).
"""

import os

# albumentations checks PyPI for a newer version on every import, including in
# every DataLoader worker. Switch that off before any submodule imports it.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

__version__ = "0.2.0"
