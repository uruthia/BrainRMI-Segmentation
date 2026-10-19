"""Training, calibration and evaluation loops."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from tqdm.auto import tqdm

from . import visualization as viz
from .calibration import best_postprocess, sweep
from .config import apply_overrides, display_path, resolve_path, save_config
from .data import build_loader, select_samples
from .losses import BCEDiceLoss
from .metrics import SegmentationMeter, binarize, bootstrap_ci, compute_metrics, per_patient
from .models import build_model, checkpoint_path, load_checkpoint, save_checkpoint
from .utils import get_device, init_wandb, provenance, seed_everything


class EarlyStopping:
    """Signals a stop when the monitored value has not improved by more than `min_delta` for `patience` epochs."""

    def __init__(self, patience: int, min_delta: float = 0.0, mode: str = "min"):
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', not {mode!r}")
        self.patience = patience
        self.min_delta = min_delta
        self.sign = 1.0 if mode == "min" else -1.0  # compare sign * value, so lower is always better
        self.best = math.inf
        self.bad_epochs = 0

    def step(self, value: float) -> bool:
        """Record one epoch. Returns True when it is a new best."""
        if self.sign * value < self.best - self.min_delta:
            self.best = self.sign * value
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def stop(self) -> bool:
        return self.bad_epochs >= self.patience


def build_optimizer(model: nn.Module, train_cfg: dict) -> torch.optim.Optimizer:
    """Any torch.optim class by name, e.g. {name: SGD, params: {momentum: 0.9}}."""
    opt = train_cfg["optimizer"]
    return getattr(torch.optim, opt["name"])(model.parameters(), lr=train_cfg["lr"], **(opt.get("params") or {}))


def _run_epoch(model, loader, loss_fn, device, threshold, optimizer=None, grad_clip=None, desc=""):
    """One pass over `loader`: trains when an optimizer is given, otherwise only evaluates."""
    training = optimizer is not None
    model.train(training)
    meter = SegmentationMeter()
    total_loss, seen = torch.zeros((), device=device), 0
    with torch.set_grad_enabled(training):
        for images, masks in tqdm(loader, desc=desc, leave=False):
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            loss = loss_fn(logits, masks)
            if training:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total_loss += loss.detach() * len(images)
            seen += len(images)
            meter.update(torch.sigmoid(logits.detach()) > threshold, masks)
    return {"loss": total_loss.item() / seen, **meter.compute()}


def train_one_epoch(model, loader, loss_fn, optimizer, device, threshold=0.5, grad_clip=None) -> dict:
    return _run_epoch(model, loader, loss_fn, device, threshold, optimizer, grad_clip, desc="train")


def evaluate(model, loader, loss_fn, device, threshold=0.5) -> dict:
    return _run_epoch(model, loader, loss_fn, device, threshold, desc="eval")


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


def run_calibration(model, cfg: dict, device, loader=None) -> tuple[dict, pd.DataFrame]:
    """Threshold and minimum area with the best Dice on cfg["calibration"]["split"] (validation by default)."""
    c = cfg["calibration"]
    loader = loader or build_loader(cfg, c["split"])
    probs, masks, _ = predict_split(model, loader, device)
    table = sweep(probs, masks, c["thresholds"], c["min_areas"])
    return best_postprocess(table, "dice"), table


def run_training(cfg: dict, on_epoch: Callable[[int, dict], None] | None = None) -> dict:
    """Train one model as described by `cfg`. Returns the metrics of the best epoch.

    The best epoch is the one with the best training.monitor value on the validation split.
    Writes results/<run_name>/{config.yaml, history.csv, curves.png, calibration.csv} and, if
    training.save_checkpoint, the best epoch to models/<run_name>.pth.
    `on_epoch(epoch, val_metrics)` is called after every epoch; an exception it raises (e.g. to prune a
    hyper-parameter search trial) ends the training.
    """
    seed_everything(cfg["seed"])
    device = get_device(cfg["device"])
    tcfg = cfg["training"]
    monitor = tcfg["monitor"]
    train_loader = build_loader(cfg, "train", train=True)
    val_loader = build_loader(cfg, "val")
    out_dir = resolve_path(cfg["paths"]["results_dir"]) / cfg["run_name"]
    save_config(cfg, out_dir / "config.yaml")  # after the data loaded, so a failed start leaves nothing behind
    model = build_model(cfg).to(device)
    optimizer = build_optimizer(model, tcfg)
    warmup_epochs = tcfg["warmup_epochs"]
    warmup = LambdaLR(optimizer, lambda e: min((e + 1) / warmup_epochs, 1.0)) if warmup_epochs else None
    plateau = (ReduceLROnPlateau(optimizer, mode=monitor["mode"], **tcfg["scheduler"])
               if tcfg["scheduler"] else None)
    stopper = EarlyStopping(**tcfg["early_stopping"], mode=monitor["mode"])
    loss_fn = BCEDiceLoss(**(tcfg.get("loss") or {}))
    threshold = cfg["postprocess"]["threshold"]
    print(f"{cfg['run_name']}: {len(train_loader.dataset)} train / {len(val_loader.dataset)} val slices on {device}")

    history, best, best_state = [], {}, None
    with init_wandb(cfg, job_type="train") as run:
        for epoch in range(1, tcfg["epochs"] + 1):
            train_m = train_one_epoch(model, train_loader, loss_fn, optimizer, device, threshold, tcfg["grad_clip"])
            val_m = evaluate(model, val_loader, loss_fn, device, threshold)
            row = {
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                **{f"train_{k}": v for k, v in train_m.items()},
                **{f"val_{k}": v for k, v in val_m.items()},
            }
            history.append(row)
            run.log(row, step=epoch)
            print(f"epoch {epoch:3d}  loss {train_m['loss']:.4f}/{val_m['loss']:.4f}  "
                  f"val dice {val_m['dice']:.4f}  val iou {val_m['iou']:.4f}  lr {row['lr']:.1e}")

            value = val_m[monitor["metric"]]
            if on_epoch is not None:
                on_epoch(epoch, val_m)
            if stopper.step(value):
                best = row
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if tcfg["save_checkpoint"]:  # saved now too, so a crash later keeps the best epoch so far
                    save_checkpoint(checkpoint_path(cfg), model, cfg, epoch, val_m)
            if warmup is not None and epoch < warmup_epochs:
                warmup.step()
            elif plateau is not None:
                plateau.step(value)
            if stopper.stop:
                print(f"Early stopping: no improvement of val {monitor['metric']} for {stopper.patience} epochs")
                break

        if best_state is not None and cfg["calibration"]["enabled"]:
            model.load_state_dict(best_state)
            cfg["postprocess"], table = run_calibration(
                model, cfg, device, val_loader if cfg["calibration"]["split"] == "val" else None)
            table.to_csv(out_dir / "calibration.csv", index=False)
            print(f"Calibrated on {cfg['calibration']['split']}: {cfg['postprocess']}")
            run.summary.update({f"postprocess_{k}": v for k, v in cfg["postprocess"].items()})
            if tcfg["save_checkpoint"]:
                best_val = {k[4:]: v for k, v in best.items() if k.startswith("val_")}
                save_checkpoint(checkpoint_path(cfg), model, cfg, best["epoch"], best_val)
            save_config(cfg, out_dir / "config.yaml")
        run.summary.update({f"best_{k}": v for k, v in best.items()})

    history = pd.DataFrame(history)
    history.to_csv(out_dir / "history.csv", index=False)
    viz.save_figure(viz.plot_history(history, **monitor), out_dir / "curves.png")
    return {"run_name": cfg["run_name"], **best}


def run_evaluation(checkpoint: str | Path | None = None, cfg: dict | None = None,
                   overrides: Iterable[str] = (), split: str | None = None) -> dict:
    """Metrics of a checkpoint on one split, with patient-level bootstrap intervals and a few prediction figures.

    Writes results/<run_name>/{metrics_<split>.json, per_patient_<split>.csv, per_slice_<split>.csv,
    predictions/*.png}. The checkpoint defaults to models/<run_name>.pth of `cfg`; its calibrated post-processing is used.
    """
    checkpoint = checkpoint or checkpoint_path(cfg)
    model, cfg = load_checkpoint(checkpoint, cfg)
    cfg = apply_overrides(cfg, overrides)
    device = get_device(cfg["device"])
    model.to(device)
    split = split or cfg["evaluation"]["split"]

    loader = build_loader(cfg, split)
    dataset = loader.dataset
    probs, masks, loss = predict_split(model, loader, device, BCEDiceLoss())
    header = {"checkpoint": display_path(checkpoint)}
    report, preds = _report(cfg, split, header, probs, masks, dataset.df, loss, device)

    out_dir = resolve_path(cfg["paths"]["results_dir"]) / cfg["run_name"]
    for idx in select_samples(dataset.df, cfg["evaluation"]["n_prediction_samples"], seed=cfg["seed"]):
        row = dataset.df.iloc[idx]
        image, mask = dataset.raw(idx)
        name = f"{row['patient']}_{row['slice_num']}"
        fig = viz.plot_prediction(image, mask, probs[idx].astype(np.float32), preds[idx],
                                  title=f"{cfg['run_name']} | {name}")
        viz.save_figure(fig, out_dir / "predictions" / f"{name}.png")
    return report


def _report(cfg: dict, split: str, header: dict, probs, masks, df: pd.DataFrame, loss, device) -> tuple[dict, np.ndarray]:
    """Post-process `probs` with cfg["postprocess"], score them against `masks` and write the reports.

    Writes results/<run_name>/{metrics_<split>.json, per_patient_<split>.csv, per_slice_<split>.csv}.
    Returns the report and the binary predictions.
    """
    pp = cfg["postprocess"]
    preds = binarize(probs, pp["threshold"], pp["min_area"])
    meter = SegmentationMeter()
    meter.update(preds, masks)
    counts, patients = meter.per_slice(), df["patient"]

    out_dir = resolve_path(cfg["paths"]["results_dir"]) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    per_patient(counts, patients).to_csv(out_dir / f"per_patient_{split}.csv", index=False)
    counts.insert(0, "slice_num", df["slice_num"].to_numpy())
    counts.insert(0, "patient", patients.to_numpy())
    counts.to_csv(out_dir / f"per_slice_{split}.csv", index=False)  # input of scripts/compare.py
    counts = counts.drop(columns=["patient", "slice_num"])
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

    Each checkpoint reads the data with its own settings (normalisation, 2.5D input). The averaged
    probabilities change, so the post-processing is calibrated again on cfg["calibration"]["split"].
    One checkpoint with tta=True gives "TTA only". Settings other than the models (paths, seed,
    evaluation, calibration grid) come from the first checkpoint's config, or from `cfg`.
    Writes results/<name>/{calibration.csv, metrics_<split>.json, per_patient_<split>.csv, per_slice_<split>.csv}.
    """
    sums, base, frames = {}, None, {}
    for checkpoint in checkpoints:
        model, model_cfg = load_checkpoint(checkpoint, cfg)
        model_cfg = apply_overrides(model_cfg, overrides)
        base = base or model_cfg
        calib_split, eval_split = base["calibration"]["split"], split or base["evaluation"]["split"]
        device = get_device(model_cfg["device"])
        model.to(device)
        for s in dict.fromkeys((calib_split, eval_split)):
            loader = build_loader(model_cfg, s)
            probs, masks, _ = predict_split(model, loader, device, tta=tta)
            if s in frames and not loader.dataset.df[["patient", "slice_num"]].equals(frames[s][0]):
                raise ValueError(f"{checkpoint} reads different {s} slices than the other checkpoints")
            frames[s] = (loader.dataset.df[["patient", "slice_num"]], masks)
            sums[s] = sums.get(s, 0) + probs.astype(np.float32)

    cfg = {**base, "run_name": name}
    probs = {s: total / len(checkpoints) for s, total in sums.items()}
    c = cfg["calibration"]
    table = sweep(probs[calib_split], frames[calib_split][1], c["thresholds"], c["min_areas"])
    cfg["postprocess"] = best_postprocess(table, "dice")
    out_dir = resolve_path(cfg["paths"]["results_dir"]) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "calibration.csv", index=False)
    header = {"checkpoints": [display_path(p) for p in checkpoints], "tta": tta}
    df, masks = frames[eval_split]
    report, _ = _report(cfg, eval_split, header, probs[eval_split], masks, df, None, device)
    return report
