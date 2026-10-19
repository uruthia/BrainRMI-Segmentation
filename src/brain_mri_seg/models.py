"""Model construction, checkpoints and the default Grad-CAM layer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch import nn

from .config import resolve_path
from .custom_models import AttentionUnet, TransUNet, UNETR
from .data import in_channels
from .utils import provenance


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


@torch.no_grad()
def predict_proba(model: nn.Module, image: torch.Tensor) -> np.ndarray:
    """Tumor probability map (H, W) for one (C, H, W) image tensor."""
    device = next(model.parameters()).device
    logits = model(image.unsqueeze(0).to(device))
    return torch.sigmoid(logits)[0, 0].cpu().numpy()


def get_target_layer(model: nn.Module, spec: str = "auto") -> nn.Module:
    """Layer whose activations Grad-CAM explains: the last encoder block, or any module path."""
    if spec != "auto":
        return model.get_submodule(spec)
    if hasattr(model, "bottleneck"):  # TransUNet, UNETR: the transformer output as a 1/16 feature map
        return model.bottleneck
    encoder = model.encoder
    if hasattr(encoder, "layer4"):  # ResNet encoders
        return encoder.layer4[-1]
    if hasattr(encoder, "_blocks"):  # EfficientNet encoders
        return encoder._blocks[-1]
    raise ValueError(f"No default Grad-CAM layer for {type(encoder).__name__}: set gradcam.target_layer.")
