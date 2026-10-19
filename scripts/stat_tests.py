"""Significance tests for the paired comparison of evaluated runs (one score per test patient).

    python scripts/stat_tests.py --baseline unet_resnet34 --runs unet_efficientnet_b2 ensemble_r34_b2_tta \\
        --set paths.results_dir=results/benchmark

Needs results/<run>/per_slice_test.csv (written by evaluate.py and ensemble.py). For the patient Dice and
the tumor-slice Dice it runs a Friedman test over all runs, then Wilcoxon signed-rank and sign-flip
permutation tests of every run against the baseline (Holm-adjusted). Writes results/stat_tests.{csv,md}.
"""

import argparse

import pandas as pd

from brain_mri_seg.config import load_config, resolve_path
from brain_mri_seg.stats import (SCORES, all_pairs, baseline_pairs, compare_pairs, friedman, score_table,
                                 to_markdown)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--all-pairs", action="store_true", help="also test every pair of runs against each other")
    parser.add_argument("--config", default="configs/default.yaml", help="source of results_dir and seed")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    results_dir, seed = resolve_path(cfg["paths"]["results_dir"]), cfg["seed"]
    runs = [args.baseline, *args.runs]

    csv_parts, md = [], []
    for metric in SCORES:
        scores = score_table(results_dir, runs, args.split, metric)
        g = friedman(scores)
        md.append(f"## {metric} per patient ({g['patients']} patients, {g['runs']} runs)\n")
        md.append(f"Friedman over all runs: chi2 = {g['statistic']:.2f}, p = {g['p']:.3f}\n")
        tables = {"baseline": compare_pairs(scores, baseline_pairs(args.baseline, args.runs), seed)}
        if args.all_pairs:
            tables["all pairs"] = compare_pairs(scores, all_pairs(runs), seed)
        for name, table in tables.items():
            md += [f"### {name} (difference B - A, Holm over {len(table)} tests)\n", to_markdown(table)]
            csv_parts.append(table.assign(score=metric, family=name))
    md.append("With few patients the tests have low power: a large p-value is not evidence that two runs are equal.\n")

    pd.concat(csv_parts, ignore_index=True).to_csv(results_dir / "stat_tests.csv", index=False)
    (results_dir / "stat_tests.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
