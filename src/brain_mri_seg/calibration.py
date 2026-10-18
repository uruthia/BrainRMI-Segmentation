"""Choice of the post-processing (probability threshold, minimum component area) on the validation split."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .metrics import compute_metrics


def _component_counts(pred: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Area and true-positive pixels of every connected component of `pred` (background excluded)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    tp = np.bincount(labels[truth], minlength=n)
    return stats[1:, cv2.CC_STAT_AREA], tp[1:]


def sweep(probs: np.ndarray, masks: np.ndarray, thresholds, min_areas) -> pd.DataFrame:
    """Metrics of every (threshold, min_area) pair. `probs` (N, H, W) floats, `masks` (N, H, W) booleans.

    Connected components are found once per threshold and slice; each minimum area then
    only decides which components are kept, so the sweep stays fast.
    """
    pixels = probs.shape[1] * probs.shape[2]
    truth_area = masks.reshape(len(masks), -1).sum(1)
    rows = []
    for threshold in thresholds:
        comps = [_component_counts(p > threshold, m) for p, m in zip(probs, masks)]
        for min_area in min_areas:
            tp = np.array([t[a >= min_area].sum() for a, t in comps])
            fp = np.array([(a - t)[a >= min_area].sum() for a, t in comps])
            fn = truth_area - tp
            counts = pd.DataFrame({"tp": tp, "fp": fp, "fn": fn, "tn": pixels - tp - fp - fn})
            rows.append({"threshold": float(threshold), "min_area": int(min_area), **compute_metrics(counts)})
    return pd.DataFrame(rows)


def best_postprocess(table: pd.DataFrame, metric: str = "dice") -> dict:
    """The pair with the highest `metric`; ties go to the first pair in the table."""
    best = table.loc[table[metric].idxmax()]
    return {"threshold": float(best["threshold"]), "min_area": int(best["min_area"])}
