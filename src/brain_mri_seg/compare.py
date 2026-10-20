"""Paired comparison of evaluated runs against a baseline on the same split."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .metrics import COUNTS, compute_metrics, paired_bootstrap
from .results import load_paired_counts

METRICS = ["dice", "iou", "tumor_dice", "detection_acc", "empty_fp_rate"]  # the columns of the comparison


def compare_runs(results_dir: str | Path, baseline: str, runs: list[str], split: str = "test",
                 n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """One row per run (baseline first): its metrics, and for every metric the difference to the
    baseline with a 95% paired patient-level bootstrap interval (`d_<metric>`, `d_<metric>_lo/_hi`)."""
    tables = load_paired_counts(results_dir, [baseline, *runs], split)
    base = tables[baseline]
    rows = []
    for run, other in tables.items():
        a, b = base[COUNTS], other[COUNTS]
        diff = paired_bootstrap(a, b, base["patient"], n=n, seed=seed)
        row = {"run": run, **{k: v for k, v in compute_metrics(b).items() if k in METRICS}}
        for k in METRICS:
            row[f"d_{k}"] = diff[k]["diff"]
            row[f"d_{k}_lo"], row[f"d_{k}_hi"] = diff[k]["ci95"]
        rows.append(row)
    return pd.DataFrame(rows)


def verdict(lo: float, hi: float, higher_is_better: bool = True) -> str:
    """"within noise" when the interval of the difference contains 0."""
    if lo <= 0 <= hi:
        return "within noise"
    return "better" if (lo > 0) == higher_is_better else "worse"


def comparison_markdown(table: pd.DataFrame) -> str:
    """Compact table: Dice and tumor-slice Dice with their paired difference to the baseline (first row)."""
    lines = [
        "| Run | Dice | ΔDice (95% CI) | Tumor-slice Dice | ΔTumor-slice Dice (95% CI) | Detection | Empty FP | Verdict (Dice) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, r in table.iterrows():
        if i == 0:
            d_dice = d_tumor = "baseline"
            word = "–"
        else:
            d_dice = f"{r.d_dice:+.3f} ({r.d_dice_lo:+.3f}, {r.d_dice_hi:+.3f})"
            d_tumor = f"{r.d_tumor_dice:+.3f} ({r.d_tumor_dice_lo:+.3f}, {r.d_tumor_dice_hi:+.3f})"
            word = verdict(r.d_dice_lo, r.d_dice_hi)
        lines.append(f"| {r.run} | {r.dice:.3f} | {d_dice} | {r.tumor_dice:.3f} | {d_tumor} | "
                     f"{r.detection_acc:.1%} | {r.empty_fp_rate:.1%} | {word} |")
    return "\n".join(lines) + "\n"


def write_comparison(table: pd.DataFrame, out_dir: str | Path, meta: dict) -> None:
    """results/comparison.{csv,md,json}: the table, a readable version and the settings used."""
    out_dir = Path(out_dir)
    table.to_csv(out_dir / "comparison.csv", index=False)
    (out_dir / "comparison.md").write_text(comparison_markdown(table))
    (out_dir / "comparison.json").write_text(json.dumps(meta, indent=2))
