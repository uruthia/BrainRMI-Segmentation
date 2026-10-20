"""Compare evaluated runs with a baseline on the same test slices (paired patient-level bootstrap).

    python scripts/compare.py --baseline unet_resnet34 --runs unet_resnet34_tta ensemble_r34_b2_tta \\
        --set paths.results_dir=results/benchmark

Needs <results_dir>/<run>/per_slice_test.csv (written by evaluate.py and ensemble.py).
Writes <results_dir>/comparison.{csv,md,json}. A difference whose 95% interval contains 0 is "within noise".
"""

from brain_mri_seg.cli import add_run_comparison, make_parser
from brain_mri_seg.compare import compare_runs, comparison_markdown, write_comparison
from brain_mri_seg.config import load_config, resolve_path


def main() -> None:
    parser = make_parser(__doc__, "source of results_dir, bootstrap and seed", config_default="configs/default.yaml")
    add_run_comparison(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    n, seed = cfg["evaluation"]["bootstrap"], cfg["seed"]
    table = compare_runs(results_dir, args.baseline, args.runs, args.split, n=n, seed=seed)
    write_comparison(table, results_dir, {"baseline": args.baseline, "runs": args.runs, "split": args.split,
                                          "bootstrap": n, "seed": seed})
    print(comparison_markdown(table))


if __name__ == "__main__":
    main()
