"""Hyper-parameter grid search: one short training run per combination of the `grid` values.

    python scripts/grid_search.py --config configs/grid_search.yaml --dry-run
    python scripts/grid_search.py --config configs/grid_search.yaml

The best epoch of every run is collected in <results_dir>/summary.csv (rewritten after each run).
"""

import argparse

import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402

from brain_mri_seg.config import describe_value, expand_grid, get_by_path, load_config, resolve_path  # noqa: E402
from brain_mri_seg.engine import run_training  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="grid-search YAML file")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    parser.add_argument("--dry-run", action="store_true", help="only list the runs")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    runs = expand_grid(cfg)
    print(f"{len(runs)} runs")
    if args.dry_run:
        for run_cfg in runs:
            print(" ", run_cfg["run_name"])
        return

    summary_path = resolve_path(cfg["paths"]["results_dir"]) / "summary.csv"
    rows = []
    for i, run_cfg in enumerate(runs, 1):
        print(f"\n[{i}/{len(runs)}] {run_cfg['run_name']}")
        params = {key: describe_value(get_by_path(run_cfg, key)) for key in cfg["grid"]}
        rows.append({**params, **run_training(run_cfg)})
        pd.DataFrame(rows).to_csv(summary_path, index=False)
    print(f"\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
