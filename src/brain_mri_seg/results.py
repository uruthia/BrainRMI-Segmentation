"""Where a run writes its outputs, and reading back the per-slice counts of evaluated runs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import resolve_path

SLICE_KEYS = ["patient", "slice_num"]  # identify a slice in the per-slice tables


def run_dir(cfg: dict, name: str | None = None) -> Path:
    """results/<run_name>/ of `cfg` (or results/<name>/), under paths.results_dir."""
    return resolve_path(cfg["paths"]["results_dir"]) / (name or cfg["run_name"])


def slice_name(row) -> str:
    """"<patient>_<slice_num>", the file name of a slice's figures."""
    return f"{row['patient']}_{row['slice_num']}"


def load_counts(results_dir: str | Path, run: str, split: str = "test") -> pd.DataFrame:
    """Per-slice pixel counts that run_evaluation / run_ensemble_evaluation wrote for `run`."""
    return pd.read_csv(Path(results_dir) / run / f"per_slice_{split}.csv")


def load_paired_counts(results_dir: str | Path, runs: list[str], split: str = "test") -> dict[str, pd.DataFrame]:
    """`load_counts` of every run, rows in the order of the first run, after checking they all scored the
    same slices (paired comparisons are only valid then)."""
    first = load_counts(results_dir, runs[0], split)
    order = pd.MultiIndex.from_frame(first[SLICE_KEYS])
    tables = {}
    for run in runs:
        table = load_counts(results_dir, run, split)
        keys = pd.MultiIndex.from_frame(table[SLICE_KEYS])
        if keys.has_duplicates or len(keys) != len(order) or not keys.sort_values().equals(order.sort_values()):
            raise ValueError(f"{run} was not evaluated on the same {split} slices as {runs[0]}")
        tables[run] = table.set_index(keys).loc[order].reset_index(drop=True)
    return tables
