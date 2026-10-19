"""Post-processing of probability maps and segmentation metrics over a whole split."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch

COUNTS = ["tp", "fp", "fn", "tn"]  # pixel counts per slice, the columns of every per-slice table
METRICS = ("dice", "iou", "pixel_acc", "detection_acc", "tumor_dice", "empty_fp_rate")


def components(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Connected components (8-connectivity) of a 2-D boolean mask: the label image and the area of
    every label (label 0 is the background)."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return labels, stats[:, cv2.CC_STAT_AREA]


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Drop the connected components of a 2-D boolean mask smaller than `min_area` pixels."""
    if min_area <= 0 or not mask.any():
        return mask
    labels, areas = components(mask)
    keep = areas >= min_area
    keep[0] = False  # the background
    return keep[labels]


def binarize(prob, threshold: float = 0.5, min_area: int = 0) -> np.ndarray:
    """Tumor mask from probabilities: `prob > threshold`, then small components removed.

    `prob` is one slice (H, W) or a stack (N, H, W) / (N, 1, H, W), as a numpy array or tensor.
    """
    if isinstance(prob, torch.Tensor):
        prob = prob.detach().float().cpu().numpy()
    pred = prob > threshold
    if min_area > 0:
        flat = pred.reshape(-1, *pred.shape[-2:])
        flat = np.stack([remove_small_components(m, min_area) for m in flat])
        pred = flat.reshape(pred.shape)
    return pred


class SegmentationMeter:
    """Pixel counts per slice over many batches; the metrics are computed once at the end.

      dice           = 2TP / (2TP + FP + FN)          on the counts summed over the split
      iou            = TP / (TP + FP + FN)
      pixel_acc      = (TP + TN) / all pixels
      detection_acc  = share of slices where "some tumor predicted" matches "some tumor in the mask"
      tumor_dice     = mean Dice of the slices that contain tumor (every tumor weighs the same)
      empty_fp_rate  = share of tumor-free slices with some tumor predicted
    """

    def __init__(self):
        self._counts = []  # one (N, 4) tensor per batch: tp, fp, fn, tn of every slice

    @torch.no_grad()
    def update(self, pred: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray) -> None:
        """`pred` and `target`: boolean (or {0, 1}) masks of shape (N, 1, H, W) or (N, H, W)."""
        pred, truth = torch.as_tensor(pred).bool(), torch.as_tensor(target) > 0.5
        pred, truth = pred.reshape(len(pred), -1), truth.reshape(len(truth), -1).to(pred.device)
        counts = torch.stack([
            (pred & truth).sum(1), (pred & ~truth).sum(1), (~pred & truth).sum(1), (~pred & ~truth).sum(1),
        ], dim=1)
        self._counts.append(counts)  # stays on the device: no synchronisation per batch

    def per_slice(self) -> pd.DataFrame:
        """One row per slice, in the order they were seen: tp, fp, fn, tn."""
        counts = torch.cat(self._counts).cpu().numpy() if self._counts else np.zeros((0, 4), dtype=np.int64)
        return pd.DataFrame(counts, columns=COUNTS)

    def compute(self) -> dict[str, float]:
        return compute_metrics(self.per_slice())


def dice_from_counts(tp, fp, fn):
    """Dice of every entry of the count arrays; 1 where there is nothing to find and nothing predicted."""
    tp, fp, fn = (np.asarray(x, dtype=np.float64) for x in (tp, fp, fn))
    errors = tp + fp + fn
    return np.where(errors > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 1.0)


def compute_metrics(counts: pd.DataFrame) -> dict[str, float]:
    """Metrics of `SegmentationMeter` from a per-slice table with columns tp, fp, fn, tn."""
    if counts.empty:
        return {k: float("nan") for k in METRICS}
    tp, fp, fn, tn = (counts[c].to_numpy(dtype=np.float64) for c in COUNTS)
    TP, FP, FN, TN = tp.sum(), fp.sum(), fn.sum(), tn.sum()
    errors = TP + FP + FN
    has_tumor, predicted = (tp + fn) > 0, (tp + fp) > 0
    return {
        "dice": float(2 * TP / (2 * TP + FP + FN)) if errors else 1.0,
        "iou": float(TP / errors) if errors else 1.0,
        "pixel_acc": float((TP + TN) / (errors + TN)),
        "detection_acc": float((has_tumor == predicted).mean()),
        "tumor_dice": float(dice_from_counts(tp, fp, fn)[has_tumor].mean()) if has_tumor.any() else float("nan"),
        "empty_fp_rate": float(predicted[~has_tumor].mean()) if (~has_tumor).any() else float("nan"),
    }


def per_patient(counts: pd.DataFrame, patients) -> pd.DataFrame:
    """Dice of every patient (from their summed pixel counts), with their number of slices."""
    df = counts.assign(patient=list(patients), slices=1, tumor_slices=(counts["tp"] + counts["fn"]) > 0)
    table = df.groupby("patient")[["slices", "tumor_slices", "tp", "fp", "fn"]].sum()
    table["dice"] = dice_from_counts(table["tp"], table["fp"], table["fn"])
    return table.reset_index()


def percentile_interval(samples, level: float = 0.95) -> tuple[float, float]:
    """Central `level` interval of bootstrap samples (NaN samples are ignored)."""
    tail = (1 - level) / 2
    samples = pd.Series(np.asarray(samples, dtype=float))
    return float(samples.quantile(tail)), float(samples.quantile(1 - tail))


def _patient_groups(counts: pd.DataFrame, patients) -> list[np.ndarray]:
    """Row positions of every patient's slices."""
    return [idx for _, idx in counts.groupby(pd.Index(list(patients))).indices.items()]


def bootstrap_ci(counts: pd.DataFrame, patients, n: int = 1000, seed: int = 0,
                 level: float = 0.95) -> dict[str, list[float]]:
    """Confidence intervals of every metric, resampling patients (not slices) with replacement.

    Slices of one patient are correlated, so the patient is the unit that is resampled.
    """
    if n <= 0:
        return {}
    groups = _patient_groups(counts, patients)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n):
        picked = rng.integers(len(groups), size=len(groups))
        samples.append(compute_metrics(counts.iloc[np.concatenate([groups[i] for i in picked])]))
    samples = pd.DataFrame(samples)
    return {k: list(percentile_interval(samples[k], level)) for k in samples}


def paired_bootstrap(counts_a: pd.DataFrame, counts_b: pd.DataFrame, patients, n: int = 1000, seed: int = 0,
                     level: float = 0.95) -> dict[str, dict]:
    """Difference b - a of every metric, with a confidence interval from a paired patient-level bootstrap.

    `counts_a` and `counts_b` are per-slice tables of two models on the same slices, in the same order.
    Each resample draws patients once and scores both models on them, so the patient-to-patient
    variation that both share cancels out. An interval that contains 0 means "within noise".
    """
    if len(counts_a) != len(counts_b):
        raise ValueError("Both count tables must hold the same slices in the same order")
    counts_a, counts_b = counts_a.reset_index(drop=True), counts_b.reset_index(drop=True)
    observed = pd.Series(compute_metrics(counts_b)) - pd.Series(compute_metrics(counts_a))
    groups = _patient_groups(counts_a, patients)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        samples.append(pd.Series(compute_metrics(counts_b.iloc[rows])) - pd.Series(compute_metrics(counts_a.iloc[rows])))
    samples = pd.DataFrame(samples)
    return {k: {"diff": float(observed[k]), "ci95": list(percentile_interval(samples[k], level))}
            for k in observed.index}
