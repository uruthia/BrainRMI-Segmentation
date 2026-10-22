"""Significance tests for the paired comparison of evaluated runs (one score per test patient).

    python scripts/stat_tests.py --baseline unet_resnet34 --runs unet_efficientnet_b2 ensemble_r34_b2_tta \\
        --set paths.results_dir=results/benchmark

Needs <results_dir>/<run>/per_slice_test.csv (written by evaluate.py and ensemble.py). For the patient Dice and
the tumor-slice Dice it runs a Friedman test over all runs (from 3 runs on) with the Nemenyi average ranks and
critical-difference diagram, then Wilcoxon signed-rank and sign-flip permutation tests of every run against the
baseline (Holm-adjusted).
Writes <results_dir>/stat_tests.{csv,md} and cd_dice.pdf, cd_tumor_dice.pdf (from 3 runs on).
"""

from brain_mri_seg.cli import add_run_comparison, make_parser
from brain_mri_seg.config import load_config, resolve_path
from brain_mri_seg.stats import write_report


def main() -> None:
    parser = make_parser(__doc__, "source of results_dir and seed", config_default="configs/default.yaml")
    add_run_comparison(parser)
    parser.add_argument("--all-pairs", action="store_true", help="also test every pair of runs against each other")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    print(write_report(resolve_path(cfg["paths"]["results_dir"]), args.baseline, args.runs, args.split,
                       every_pair=args.all_pairs, seed=cfg["seed"]))


if __name__ == "__main__":
    main()
