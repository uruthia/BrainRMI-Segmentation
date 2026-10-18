"""Training and evaluation loops."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import pandas as pd
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from tqdm.auto import tqdm

from . import visualization as viz
from .config import apply_overrides, resolve_path, save_config
from .data import build_loader, select_samples
from .losses import BCEDiceLoss
from .metrics import SegmentationMeter
from .models import build_model, checkpoint_path, load_checkpoint, predict_proba, save_checkpoint
from .utils import get_device, init_wandb, seed_everything


class EarlyStopping:
    """Signals a stop when the val loss has not improved by more than `min_delta` for `patience` epochs."""

    def __init__(self, patience: int, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = math.inf
        self.bad_epochs = 0

    def step(self, val_loss: float) -> bool:
        """Record one epoch. Returns True when it is a new best."""
        if val_loss < self.best - self.min_delta:
            self.best = val_loss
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
    meter = SegmentationMeter(threshold)
    total_loss, seen = 0.0, 0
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
            total_loss += loss.item() * len(images)
            seen += len(images)
            meter.update(logits.detach(), masks)
    return {"loss": total_loss / seen, **meter.compute()}


def train_one_epoch(model, loader, loss_fn, optimizer, device, threshold=0.5, grad_clip=None) -> dict:
    return _run_epoch(model, loader, loss_fn, device, threshold, optimizer, grad_clip, desc="train")


def evaluate(model, loader, loss_fn, device, threshold=0.5) -> dict:
    return _run_epoch(model, loader, loss_fn, device, threshold, desc="eval")


def run_training(cfg: dict) -> dict:
    """Train one model as described by `cfg`. Returns the metrics of the best epoch.

    Writes results/<run_name>/{config.yaml, history.csv, curves.png} and, if
    training.save_checkpoint, the best epoch (lowest val loss) to models/<run_name>.pth.
    """
    seed_everything(cfg["seed"])
    device = get_device(cfg["device"])
    tcfg = cfg["training"]
    train_loader = build_loader(cfg, "train", train=True)
    val_loader = build_loader(cfg, "val")
    out_dir = resolve_path(cfg["paths"]["results_dir"]) / cfg["run_name"]
    save_config(cfg, out_dir / "config.yaml")  # after the data loaded, so a failed start leaves nothing behind
    model = build_model(cfg).to(device)
    optimizer = build_optimizer(model, tcfg)
    warmup_epochs = tcfg["warmup_epochs"]
    warmup = LambdaLR(optimizer, lambda e: min((e + 1) / warmup_epochs, 1.0)) if warmup_epochs else None
    plateau = ReduceLROnPlateau(optimizer, mode="min", **tcfg["scheduler"]) if tcfg["scheduler"] else None
    stopper = EarlyStopping(**tcfg["early_stopping"])
    loss_fn = BCEDiceLoss()
    print(f"{cfg['run_name']}: {len(train_loader.dataset)} train / {len(val_loader.dataset)} val slices on {device}")

    history, best = [], {}
    with init_wandb(cfg, job_type="train") as run:
        for epoch in range(1, tcfg["epochs"] + 1):
            train_m = train_one_epoch(model, train_loader, loss_fn, optimizer, device, tcfg["threshold"], tcfg["grad_clip"])
            val_m = evaluate(model, val_loader, loss_fn, device, tcfg["threshold"])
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

            if stopper.step(val_m["loss"]):
                best = row
                if tcfg["save_checkpoint"]:
                    save_checkpoint(checkpoint_path(cfg), model, cfg, epoch, val_m)
            if warmup is not None and epoch < warmup_epochs:
                warmup.step()
            elif plateau is not None:
                plateau.step(val_m["loss"])
            if stopper.stop:
                print(f"Early stopping: no val loss improvement for {stopper.patience} epochs")
                break
        run.summary.update({f"best_{k}": v for k, v in best.items()})

    history = pd.DataFrame(history)
    history.to_csv(out_dir / "history.csv", index=False)
    viz.save_figure(viz.plot_history(history), out_dir / "curves.png")
    return {"run_name": cfg["run_name"], **best}


def run_evaluation(checkpoint: str | Path | None = None, cfg: dict | None = None,
                   overrides: Iterable[str] = (), split: str | None = None) -> dict:
    """Metrics of a checkpoint on one split, plus a few prediction figures.

    Writes results/<run_name>/metrics_<split>.json and results/<run_name>/predictions/*.png.
    The checkpoint defaults to models/<run_name>.pth of `cfg`.
    """
    checkpoint = checkpoint or checkpoint_path(cfg)
    model, cfg = load_checkpoint(checkpoint, cfg)
    cfg = apply_overrides(cfg, overrides)
    device = get_device(cfg["device"])
    model.to(device)
    split = split or cfg["evaluation"]["split"]
    threshold = cfg["training"]["threshold"]

    loader = build_loader(cfg, split)
    metrics = evaluate(model, loader, BCEDiceLoss(), device, threshold)
    out_dir = resolve_path(cfg["paths"]["results_dir"]) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"checkpoint": str(checkpoint), "split": split, "slices": len(loader.dataset), **metrics}
    (out_dir / f"metrics_{split}.json").write_text(json.dumps(report, indent=2))

    dataset = loader.dataset
    for idx in select_samples(dataset.df, cfg["evaluation"]["n_prediction_samples"], seed=cfg["seed"]):
        row = dataset.df.iloc[idx]
        image, mask = dataset.raw(idx)
        prob = predict_proba(model, dataset[idx][0])
        name = f"{row['patient']}_{row['slice_num']}"
        fig = viz.plot_prediction(image, mask, prob, threshold, title=f"{cfg['run_name']} | {name}")
        viz.save_figure(fig, out_dir / "predictions" / f"{name}.png")
    return report
