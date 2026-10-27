"""Non-deep-learning baseline: threshold the FLAIR z-score inside a rough brain mask, results in results/<run_name>/.

    python scripts/threshold_baseline.py --config configs/experiments/threshold_zscore.yaml
    python scripts/threshold_baseline.py --config configs/experiments/threshold_zscore.yaml --set paths.results_dir=results/benchmark

k and the minimum component area are chosen on calibration.split (val), then the
baseline is evaluated on --split like a network, so compare.py and stat_tests.py can include it.
"""

import json

from brain_mri_seg.baselines import run_threshold_baseline
from brain_mri_seg.cli import make_parser
from brain_mri_seg.config import load_config


def main() -> None:
    parser = make_parser(__doc__, config_required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], help="default: evaluation.split")
    args = parser.parse_args()
    report = run_threshold_baseline(load_config(args.config, args.set), args.split)
    print(json.dumps({k: v for k, v in report.items() if k != "provenance"}, indent=2))


if __name__ == "__main__":
    main()
