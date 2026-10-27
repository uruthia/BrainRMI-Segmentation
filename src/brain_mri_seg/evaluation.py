"""Inference on a whole split, and the evaluation reports of a checkpoint or an ensemble of checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from . import visualization as viz
from .calibration import best_postprocess, sweep
from .config import display_path
from .data import build_loader, select_samples
from .losses import build_loss
from .metrics import SegmentationMeter, binarize, bootstrap_ci, compute_metrics, per_patient
from .models import checkpoint_path, load_for_inference
from .results import SLICE_KEYS, run_dir, slice_name
from .tracking import provenance


@torch.no_grad()
def predict_split(model, loader, device, loss_fn=None, tta: bool = False) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Probabilities (N, H, W, float16) and masks (N, H, W, bool) of a whole split, in loader order, plus the mean loss.

    With tta, the probabilities are the mean over the image and its horizontal mirror (flipped back).
    The loss is always that of the plain image.
    """
    model.eval()
    probs, masks, total_loss = [], [], 0.0
    for images, target in tqdm(loader, desc="predict", leave=False):
        images = images.to(device)
        logits = model(images)
        if loss_fn is not None:
            total_loss += loss_fn(logits, target.to(device)).item() * len(images)
        prob = torch.sigmoid(logits)
        if tta:
            prob = (prob + torch.sigmoid(model(images.flip(-1))).flip(-1)) / 2
        probs.append(prob[:, 0].half().cpu().numpy())
        masks.append(target[:, 0].bool().numpy())
    loss = total_loss / len(loader.dataset) if loss_fn is not None else None
    return np.concatenate(probs), np.concatenate(masks), loss


def run_evaluation(checkpoint: str | Path | None = None, cfg: dict | None = None,
                   overrides: Iterable[str] = (), split: str | None = None) -> dict:
    """Metrics of a checkpoint on one split, with patient-level bootstrap intervals and a few prediction figures.

    Writes results/<run_name>/{metrics_<split>.json, per_patient_<split>.csv, per_slice_<split>.csv,
    predictions/*.png}. The checkpoint defaults to models/<run_name>.pth of `cfg`; its calibrated post-processing is used.
    """
    checkpoint = checkpoint or checkpoint_path(cfg)
    model, cfg, device = load_for_inference(checkpoint, cfg, overrides)
    split = split or cfg["evaluation"]["split"]

    loader = build_loader(cfg, split)
    dataset = loader.dataset
    probs, masks, loss = predict_split(model, loader, device, build_loss(cfg["training"]))
    header = {"checkpoint": display_path(checkpoint)}
    report, preds = write_split_report(cfg, split, header, probs, masks, dataset.df, loss, device)

    for idx in select_samples(dataset.df, cfg["evaluation"]["n_prediction_samples"], seed=cfg["seed"]):
        image, mask = dataset.raw(idx)
        name = slice_name(dataset.df.iloc[idx])
        fig = viz.plot_prediction(image, mask, probs[idx].astype(np.float32), preds[idx],
                                  title=f"{cfg['run_name']} | {name}")
        viz.save_figure(fig, run_dir(cfg) / "predictions" / f"{name}.png")
    return report


def write_split_report(cfg: dict, split: str, header: dict, probs, masks, df: pd.DataFrame, loss,
                       device) -> tuple[dict, np.ndarray]:
    """Post-process `probs` with cfg["postprocess"], score them against `masks` and write the reports.

    `probs` may be any per-pixel score (the threshold baselines pass z-scores), `df` the split's rows in their order.
    Writes results/<run_name>/{metrics_<split>.json, per_patient_<split>.csv, per_slice_<split>.csv}.
    Returns the report and the binary predictions.
    """
    pp = cfg["postprocess"]
    preds = binarize(probs, pp["threshold"], pp["min_area"])
    meter = SegmentationMeter()
    meter.update(preds, masks)
    counts, patients = meter.per_slice(), df["patient"]

    out_dir = run_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_patient(counts, patients).to_csv(out_dir / f"per_patient_{split}.csv", index=False)
    keyed = pd.concat([df[SLICE_KEYS].reset_index(drop=True), counts], axis=1)
    keyed.to_csv(out_dir / f"per_slice_{split}.csv", index=False)  # input of compare.py and stat_tests.py
    report = {
        **header,
        "split": split,
        "slices": len(df),
        "patients": int(patients.nunique()),
        "postprocess": {"threshold": pp["threshold"], "min_area": pp["min_area"]},
        "loss": loss,
        **compute_metrics(counts),
        "ci95": bootstrap_ci(counts, patients, n=cfg["evaluation"]["bootstrap"], seed=cfg["seed"]),
        "provenance": provenance(device),
    }
    (out_dir / f"metrics_{split}.json").write_text(json.dumps(report, indent=2))
    return report, preds


def run_ensemble_evaluation(checkpoints: list[str | Path], name: str, tta: bool = False, cfg: dict | None = None,
                            overrides: Iterable[str] = (), split: str | None = None) -> dict:
    """Average the probabilities of one or more checkpoints (optionally with flip TTA) and evaluate the result.

    Each checkpoint reads the data with its own settings (normalisation). The averaged
    probabilities change, so the post-processing is calibrated again on cfg["calibration"]["split"],
    which must differ from the evaluated split. One checkpoint with tta=True gives "TTA only".
    Settings other than the models (paths, seed, evaluation, calibration grid) come from the first
    checkpoint's config, or from `cfg`.
    Writes results/<name>/{calibration.csv, metrics_<split>.json, per_patient_<split>.csv, per_slice_<split>.csv}.
    """
    sums, first, frames = {}, None, {}
    for checkpoint in checkpoints:
        model, model_cfg, device = load_for_inference(checkpoint, cfg, overrides)
        first = first or model_cfg
        calib_split, eval_split = first["calibration"]["split"], split or first["evaluation"]["split"]
        if calib_split == eval_split:
            raise ValueError(f"The post-processing is calibrated on {calib_split}: evaluate another split.")
        for s in (calib_split, eval_split):
            loader = build_loader(model_cfg, s)
            probs, masks, _ = predict_split(model, loader, device, tta=tta)
            slices = loader.dataset.df[SLICE_KEYS]
            if s in frames and not slices.equals(frames[s][0]):
                raise ValueError(f"{checkpoint} reads different {s} slices than the other checkpoints")
            frames[s] = (slices, masks)
            sums[s] = sums.get(s, 0) + probs.astype(np.float32)

    cfg = {**first, "run_name": name}
    probs = {s: total / len(checkpoints) for s, total in sums.items()}
    c = cfg["calibration"]
    table = sweep(probs[calib_split], frames[calib_split][1], c["thresholds"], c["min_areas"])
    cfg["postprocess"] = best_postprocess(table, "dice")
    run_dir(cfg).mkdir(parents=True, exist_ok=True)
    table.to_csv(run_dir(cfg) / "calibration.csv", index=False)
    header = {"checkpoints": [display_path(p) for p in checkpoints], "tta": tta}
    df, masks = frames[eval_split]
    report, _ = write_split_report(cfg, eval_split, header, probs[eval_split], masks, df, None, device)
    return report
