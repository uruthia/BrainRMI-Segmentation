"""Compare evaluated runs with a baseline on the same test slices (paired patient-level bootstrap).

    python scripts/compare.py --baseline unet_resnet34 --runs unet_resnet34_tta unet_resnet34_2p5d

Needs results/<run>/per_slice_test.csv (written by evaluate.py and ensemble.py).
Writes results/comparison.{csv,md,json}. A difference whose 95% interval contains 0 is "within noise".
"""

import argparse

from brain_mri_seg.compare import compare_runs, to_markdown, write_comparison
from brain_mri_seg.config import load_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--config", default="configs/default.yaml", help="source of results_dir, bootstrap and seed")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    n, seed = cfg["evaluation"]["bootstrap"], cfg["seed"]
    table = compare_runs(results_dir, args.baseline, args.runs, args.split, n=n, seed=seed)
    write_comparison(table, results_dir, {"baseline": args.baseline, "runs": args.runs, "split": args.split,
                                          "bootstrap": n, "seed": seed})
    print(to_markdown(table))


if __name__ == "__main__":
    main()
