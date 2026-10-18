"""Grad-CAM figures for tumor slices -> results/<run_name>/gradcam*/ (one folder per variant).

    python scripts/gradcam.py --config configs/experiments/unet_efficientnet_b2.yaml
    python scripts/gradcam.py --checkpoint models/unet_resnet34.pth --set gradcam.n_samples=5 gradcam.use_abs_gradients=true
    python scripts/gradcam.py --checkpoint models/unet_resnet34.pth --set gradcam.target_layer=decoder.blocks.1
"""

import argparse

import matplotlib

matplotlib.use("Agg")

from brain_mri_seg.config import load_config  # noqa: E402
from brain_mri_seg.gradcam import run_gradcam  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="experiment YAML file")
    parser.add_argument("--checkpoint", help="default: models/<run_name>.pth of --config")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = parser.parse_args()
    if not (args.config or args.checkpoint):
        parser.error("pass --config, --checkpoint or both")

    cfg = load_config(args.config, args.set) if args.config else None
    saved = run_gradcam(args.checkpoint, cfg, args.set)
    print(f"{len(saved)} figures in {saved[0].parent if saved else '-'}")


if __name__ == "__main__":
    main()
