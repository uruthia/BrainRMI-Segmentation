"""Model construction and checkpoints."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Iterable

import segmentation_models_pytorch as smp
import torch
from torch import nn

from .config import apply_overrides, resolve_path
from .custom_models import AttentionUnet, TransUNet, UNETR
from .data import in_channels
from .tracking import provenance
from .utils import get_device


def build_model(cfg: dict, pretrained: bool = True) -> nn.Module:
    """Any smp architecture, AttentionUnet, TransUNet or UNETR, with one output channel of raw logits."""
    m = cfg["model"]
    weights = m["encoder_weights"] if pretrained else None
    if m["arch"] == "AttentionUnet":
        return AttentionUnet(m["encoder"], weights, in_channels(cfg), classes=1)
    if m["arch"] in ("TransUNet", "UNETR"):  # timm ViT encoders; model.encoder is only a label
        vit_model = {"TransUNet": TransUNet, "UNETR": UNETR}[m["arch"]]
        return vit_model(in_channels(cfg), classes=1, img_size=cfg["data"]["img_size"], pretrained=weights is not None)
    return smp.create_model(
        arch=m["arch"],
        encoder_name=m["encoder"],
        encoder_weights=weights,
        in_channels=in_channels(cfg),
        classes=1,
        activation=None,
    )


def checkpoint_path(cfg: dict) -> Path:
    return resolve_path(cfg["paths"]["models_dir"]) / f"{cfg['run_name']}.pth"


def save_checkpoint(path: str | Path, model: nn.Module, cfg: dict, epoch: int, metrics: dict) -> None:
    """Weights plus the config that produced them (plain types only, as torch.load expects).

    cfg["postprocess"] holds the threshold and minimum area to use with these weights.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": cfg,
            "epoch": int(epoch),
            "metrics": {k: float(v) for k, v in metrics.items()},
            "provenance": provenance(next(model.parameters()).device),
        },
        path,
    )


def load_checkpoint(path: str | Path, cfg: dict | None = None, device: str | torch.device = "cpu"):
    """Load a model for inference. Returns (model in eval mode, config).

    Accepts checkpoints written by save_checkpoint and the raw state_dicts saved by the
    original notebooks; the latter carry no config, so `cfg` must describe the model.
    The architecture, the input (size, normalisation, 2.5D context) and the calibrated post-processing
    always come from the checkpoint when it has them; other settings (paths, ...) come from `cfg` if given.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = copy.deepcopy(cfg)  # never change the caller's config
    if "state_dict" in ckpt:
        state_dict, saved = ckpt["state_dict"], ckpt["config"]
        if cfg is None:
            cfg = saved
        else:
            cfg = {**cfg, "model": saved["model"]}
            cfg["data"] = {**cfg["data"], "img_size": saved["data"]["img_size"],
                           "normalize": saved["data"].get("normalize", False),
                           "context_slices": saved["data"].get("context_slices", 0)}
            if "postprocess" in saved:
                cfg["postprocess"] = saved["postprocess"]
    elif cfg is None:
        raise ValueError(f"{path} holds only weights (original notebooks): pass the matching config too.")
    else:
        state_dict = ckpt
    model = build_model(cfg, pretrained=False)  # the checkpoint replaces the weights: nothing to download
    model.load_state_dict(state_dict)
    return model.to(device).eval(), cfg


def _model_settings(cfg: dict) -> tuple:
    """What the weights of a checkpoint were trained for: the architecture and the input."""
    d = cfg["data"]
    return copy.deepcopy(cfg["model"]), d["img_size"], d.get("normalize", False), d.get("context_slices", 0)


def load_for_inference(checkpoint: str | Path, cfg: dict | None = None,
                       overrides: Iterable[str] = ()) -> tuple[nn.Module, dict, torch.device]:
    """load_checkpoint, then the command-line overrides, then the model moved to cfg["device"].
    Returns (model in eval mode, config, device).

    Overrides of the architecture or the input (model.*, data.img_size/normalize/context_slices) are an
    error: the model is already built from the checkpoint and would not match.
    """
    model, cfg = load_checkpoint(checkpoint, cfg)
    fixed = _model_settings(cfg)
    cfg = apply_overrides(cfg, overrides)
    if _model_settings(cfg) != fixed:
        raise ValueError("The checkpoint fixes model.* and data.img_size/normalize/context_slices: "
                         "do not override them at inference.")
    device = get_device(cfg["device"])
    return model.to(device), cfg, device
