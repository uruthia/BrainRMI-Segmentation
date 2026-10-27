"""Non-deep-learning baseline: thresholding the FLAIR z-score inside a rough brain mask."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from . import visualization as viz
from .calibration import best_postprocess, sweep
from .data import load_slice, load_split, select_samples
from .evaluation import write_split_report
from .results import run_dir, slice_name

def _disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """`mask` with the background regions that do not touch the image corner (0, 0) filled in."""
    outside = mask.astype(np.uint8)
    cv2.floodFill(outside, np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), np.uint8), (0, 0), 1)
    return mask | (outside == 0)


def brain_mask(flair: np.ndarray, volume_max: float, fg_fraction: float = 0.1, radius: int = 5,
               erode: int = 2) -> np.ndarray:
    """Rough brain mask of one FLAIR slice (H, W) of a volume whose brightest voxel is `volume_max`.

    The images are not skull-stripped. The head is the pixels above fg_fraction * volume_max; the dark
    skull mostly separates the scalp from the brain, so after an erosion of `radius` pixels the largest
    component is taken as the brain, grown back inside the head, its holes filled and eroded by `erode`
    pixels to drop the rim. Returns a boolean (H, W) mask, empty when nothing is above the threshold.
    """
    head = flair > fg_fraction * volume_max
    core = cv2.erode(head.astype(np.uint8), _disk(radius))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    if n < 2:
        return np.zeros_like(head)
    largest = labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    brain = _fill_holes(cv2.dilate(largest.astype(np.uint8), _disk(radius)).astype(bool) & head)
    return cv2.erode(brain.astype(np.uint8), _disk(erode)).astype(bool) if erode > 0 else brain


def volume_scores(flair: np.ndarray, fg_fraction: float = 0.1, radius: int = 5, erode: int = 2) -> np.ndarray:
    """FLAIR z-score of one patient's slices (N, H, W uint8): (FLAIR - mean) / SD over the brain voxels of
    the whole volume, so tumor is z > k. Pixels outside the brain mask get -inf. Returns float32 (N, H, W).
    """
    volume_max = float(flair.max())
    brain = np.stack([brain_mask(s, volume_max, fg_fraction, radius, erode) for s in flair])
    scores = np.full(flair.shape, -np.inf, dtype=np.float32)
    voxels = flair[brain]
    if voxels.size == 0:
        return scores
    sd = max(float(voxels.std()), 1e-6)
    scores[brain] = (voxels.astype(np.float32) - float(voxels.mean())) / sd
    return scores


def score_split(cfg: dict, split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Scores (N, H, W float32) and masks (N, H, W bool) of a split, in the order of its rows `df`.

    The brain statistics are those of each patient's slices in the split.
    """
    df, b = load_split(cfg, split), cfg["baseline"]
    size = cfg["data"]["img_size"]
    slices = [load_slice(row.image_path, row.mask_path, size) for row in df.itertuples()]
    flair = np.stack([viz.flair(image) for image, _ in slices])
    masks = np.stack([mask for _, mask in slices]).astype(bool)
    scores = np.empty(flair.shape, dtype=np.float32)
    for rows in df.groupby("patient", sort=False).indices.values():
        scores[rows] = volume_scores(flair[rows], **b["brain_mask"])
    return scores, masks, df


def thresholds(cfg: dict) -> list[float]:
    """The values of k tried on the calibration split."""
    b = cfg["baseline"]
    return [round(float(k), 2) for k in np.arange(b["k_min"], b["k_max"] + b["k_step"] / 2, b["k_step"])]


def run_threshold_baseline(cfg: dict, split: str | None = None) -> dict:
    """Calibrate the threshold baseline on cfg["calibration"]["split"] and evaluate it on `split`.

    k and the minimum component area are the pair with the best Dice on the
    calibration split, the same choice as for the networks but over the grids in cfg["baseline"].
    Writes results/<run_name>/{calibration.csv, metrics_<split>.json, per_patient_<split>.csv,
    per_slice_<split>.csv, predictions/*.png}.
    """
    calib_split, eval_split = cfg["calibration"]["split"], split or cfg["evaluation"]["split"]
    if calib_split == eval_split:
        raise ValueError(f"The threshold is calibrated on {calib_split}: evaluate another split.")
    scores, masks, _ = score_split(cfg, calib_split)
    table = sweep(scores, masks, thresholds(cfg), cfg["baseline"]["min_areas"])
    cfg = {**cfg, "postprocess": best_postprocess(table, "dice")}
    out_dir = run_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "calibration.csv", index=False)

    scores, masks, df = score_split(cfg, eval_split)
    header = {"baseline": cfg["baseline"]}
    report, preds = write_split_report(cfg, eval_split, header, scores, masks, df, None, "cpu")

    threshold = cfg["postprocess"]["threshold"]
    for idx in select_samples(df, cfg["evaluation"]["n_prediction_samples"], seed=cfg["seed"]):
        row = df.iloc[idx]
        image, mask = load_slice(row["image_path"], row["mask_path"], cfg["data"]["img_size"])
        score = 1 / (1 + np.exp(threshold - np.clip(scores[idx], -50, 50)))  # 0.5 at the threshold, for the plot
        fig = viz.plot_prediction(image, mask, score, preds[idx], title=f"{cfg['run_name']} | {slice_name(row)}",
                                  show_mask=True)
        viz.save_figure(fig, out_dir / "predictions" / f"{slice_name(row)}.png")
    return report
