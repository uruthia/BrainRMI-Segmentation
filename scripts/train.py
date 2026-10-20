"""Train one model.

    python scripts/train.py --config configs/experiments/unet_efficientnet_b2.yaml
    python scripts/train.py --config configs/experiments/unet_resnet34.yaml --set training.epochs=5 wandb.mode=offline

Best checkpoint -> models/<run_name>.pth; history and curves -> results/<run_name>/.
"""

from brain_mri_seg.cli import make_parser
from brain_mri_seg.config import load_config
from brain_mri_seg.training import run_training


def main() -> None:
    args = make_parser(__doc__, config_required=True).parse_args()
    best = run_training(load_config(args.config, args.set))
    print("Best epoch:", {k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()})


if __name__ == "__main__":  # required: macOS starts DataLoader workers by re-importing this file
    main()
