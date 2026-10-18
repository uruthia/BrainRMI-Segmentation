"""Train one model.

    python scripts/train.py --config configs/experiments/unet_efficientnet_b2.yaml
    python scripts/train.py --config configs/experiments/unet_resnet34.yaml --set training.epochs=5 wandb.mode=offline

Best checkpoint -> models/<run_name>.pth; history and curves -> results/<run_name>/.
"""

import argparse

import matplotlib

matplotlib.use("Agg")

from brain_mri_seg.config import load_config  # noqa: E402
from brain_mri_seg.engine import run_training  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="experiment YAML file")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = parser.parse_args()
    best = run_training(load_config(args.config, args.set))
    print("Best epoch:", {k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()})


if __name__ == "__main__":  # required: macOS starts DataLoader workers by re-importing this file
    main()
