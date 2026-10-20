"""Evaluate a checkpoint: metrics JSON and prediction figures in results/<run_name>/.

    python scripts/evaluate.py --config configs/experiments/unet_resnet34.yaml       # uses models/unet_resnet34.pth
    python scripts/evaluate.py --checkpoint models/unet_resnet34.pth --split val
    python scripts/evaluate.py --config configs/experiments/unet_resnet34.yaml --checkpoint old_weights.pth

A checkpoint written by train.py carries its config. Raw weights from the original
notebooks need --config to describe the model.
"""

import json

from brain_mri_seg.cli import add_checkpoint, config_or_checkpoint, make_parser
from brain_mri_seg.evaluation import run_evaluation


def main() -> None:
    parser = make_parser(__doc__)
    add_checkpoint(parser)
    parser.add_argument("--split", choices=["train", "val", "test"], help="default: evaluation.split")
    args = parser.parse_args()
    cfg = config_or_checkpoint(parser, args)
    report = run_evaluation(args.checkpoint, cfg, args.set, args.split)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
