"""Evaluate flip test-time augmentation and/or an ensemble of checkpoints on the test split.

    python scripts/ensemble.py --checkpoints models/unet_resnet34.pth --tta --name unet_resnet34_tta
    python scripts/ensemble.py --checkpoints models/unet_resnet34.pth models/unet_efficientnet_b2.pth --tta \\
        --name ensemble_r34_b2_tta

The averaged probabilities are calibrated again on the validation split. Reports -> results/<name>/.
"""

import json

from brain_mri_seg.cli import make_parser
from brain_mri_seg.evaluation import run_ensemble_evaluation


def main() -> None:
    parser = make_parser(__doc__, config_help=None)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="checkpoints written by train.py")
    parser.add_argument("--name", required=True, help="run name of the results folder")
    parser.add_argument("--tta", action="store_true", help="average with the horizontally flipped image")
    parser.add_argument("--split", choices=["train", "test"], help="default: evaluation.split (val calibrates)")
    args = parser.parse_args()
    report = run_ensemble_evaluation(args.checkpoints, args.name, args.tta, overrides=args.set, split=args.split)
    print(json.dumps({k: v for k, v in report.items() if k != "provenance"}, indent=2))


if __name__ == "__main__":
    main()
