"""Evaluate a checkpoint: metrics JSON and prediction figures in results/<run_name>/.

    python scripts/evaluate.py --config configs/experiments/unet_resnet34.yaml       # uses models/unet_resnet34.pth
    python scripts/evaluate.py --checkpoint models/unet_resnet34.pth --split val
    python scripts/evaluate.py --config configs/experiments/unet_resnet34.yaml --checkpoint old_weights.pth

A checkpoint written by train.py carries its config. Raw weights from the original
notebooks need --config to describe the model.
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")

from brain_mri_seg.config import load_config  # noqa: E402
from brain_mri_seg.engine import run_evaluation  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="experiment YAML file")
    parser.add_argument("--checkpoint", help="default: models/<run_name>.pth of --config")
    parser.add_argument("--split", choices=["train", "val", "test"], help="default: evaluation.split")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = parser.parse_args()
    if not (args.config or args.checkpoint):
        parser.error("pass --config, --checkpoint or both")

    cfg = load_config(args.config, args.set) if args.config else None
    report = run_evaluation(args.checkpoint, cfg, args.set, args.split)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
