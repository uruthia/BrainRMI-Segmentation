"""Training loop, with early stopping and the calibration of the post-processing on the validation split."""

from __future__ import annotations

import math
import warnings
from typing import Callable

import pandas as pd
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from tqdm.auto import tqdm

from . import visualization as viz
from .calibration import best_postprocess, sweep
from .config import save_config
from .data import build_loader
from .evaluation import predict_split
from .losses import build_loss
from .metrics import SegmentationMeter
from .models import build_model, checkpoint_path, save_checkpoint
from .results import run_dir
from .tracking import init_wandb
from .utils import get_device, seed_everything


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
    Writes results/<run_name>/{config.yaml, history.csv, curves.pdf, calibration.csv} and, if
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
    out_dir = run_dir(cfg)
    save_config(cfg, out_dir / "config.yaml")  # after the data loaded, so a failed start leaves nothing behind
    model = build_model(cfg).to(device)
    optimizer = build_optimizer(model, tcfg)
    warmup_epochs = tcfg["warmup_epochs"]
    warmup = LambdaLR(optimizer, lambda e: min((e + 1) / warmup_epochs, 1.0)) if warmup_epochs else None
    plateau = (ReduceLROnPlateau(optimizer, mode=monitor["mode"], **tcfg["scheduler"])
               if tcfg["scheduler"] else None)
    stopper = EarlyStopping(**tcfg["early_stopping"], mode=monitor["mode"])
    loss_fn = build_loss(tcfg)
    threshold = cfg["postprocess"]["threshold"]
    print(f"{cfg['run_name']}: {len(train_loader.dataset)} train / {len(val_loader.dataset)} val slices on {device}")

    history, best, best_state = [], {}, None
    with init_wandb(cfg) as run:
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
        if best_state is None:
            warnings.warn(f"val {monitor['metric']} never improved (NaN on every epoch?): no checkpoint, "
                          "no calibration. With data.limit, the validation subset may lack tumor or empty slices.")
        run.summary.update({f"best_{k}": v for k, v in best.items()})

    history = pd.DataFrame(history)
    history.to_csv(out_dir / "history.csv", index=False)
    viz.save_figure(viz.plot_history(history, **monitor), out_dir / "curves.pdf")
    return {"run_name": cfg["run_name"], **best}
