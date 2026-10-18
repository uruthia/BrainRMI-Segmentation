"""Brain MRI tumor segmentation (LGG dataset) with U-Net models and Grad-CAM."""

import os

# albumentations checks PyPI for a newer version on every import, including in
# every DataLoader worker. Switch that off before any submodule imports it.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

__version__ = "0.2.0"
