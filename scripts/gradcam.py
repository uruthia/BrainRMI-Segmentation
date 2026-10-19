"""Grad-CAM figures for tumor slices -> results/<run_name>/gradcam*/ (one folder per variant).

    python scripts/gradcam.py --config configs/experiments/unet_efficientnet_b2.yaml
    python scripts/gradcam.py --checkpoint models/unet_resnet34.pth --set gradcam.n_samples=5 gradcam.use_abs_gradients=true
    python scripts/gradcam.py --checkpoint models/unet_resnet34.pth --set gradcam.target_layer=decoder.blocks.1
"""

from brain_mri_seg.cli import add_checkpoint, config_or_checkpoint, make_parser
from brain_mri_seg.gradcam import run_gradcam


def main() -> None:
    parser = make_parser(__doc__)
    add_checkpoint(parser)
    args = parser.parse_args()
    saved = run_gradcam(args.checkpoint, config_or_checkpoint(parser, args), args.set)
    print(f"{len(saved)} figures in {saved[0].parent if saved else '-'}")


if __name__ == "__main__":
    main()
