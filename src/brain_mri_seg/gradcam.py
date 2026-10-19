"""Grad-CAM for binary segmentation models."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import visualization as viz
from .config import apply_overrides, resolve_path
from .data import build_dataset, select_samples
from .metrics import binarize
from .models import checkpoint_path, get_target_layer, load_checkpoint
from .utils import get_device


class GradCAM:
    """Which regions of a layer's feature maps drive the tumor prediction.

    Use it as a context manager so the hooks are always removed:
        with GradCAM(model, get_target_layer(model)) as cam:
            heatmap, prob = cam(image)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._handle = target_layer.register_forward_hook(self._keep_activations)

    def _keep_activations(self, module, inputs, output):
        # returns None on purpose: a forward hook that returns a value replaces the layer output
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._keep_gradients)

    def _keep_gradients(self, grad):
        self.gradients = grad.detach()

    def remove(self) -> None:
        self._handle.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()

    def __call__(self, image: torch.Tensor, use_positive_only: bool = True,
                 use_abs_gradients: bool = False, threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        """Heatmap for one (C, H, W) image. Returns (cam, prob), both (H, W) arrays in [0, 1].

        use_positive_only: explain the sum of the logits of the pixels predicted as tumor
            (sigmoid > threshold); falls back to all pixels when nothing is predicted.
        use_abs_gradients: weight the channels by the mean absolute gradient ("Grad-CAM + ABS"),
            so channels with gradients of both signs are not cancelled out.
        """
        device = next(self.model.parameters()).device
        x = image.unsqueeze(0).to(device) if image.ndim == 3 else image.to(device)
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = self.gradients = None  # never reuse the maps of a previous image
        with torch.enable_grad():
            logits = self.model(x)
            prob = torch.sigmoid(logits)
            positive = prob > threshold
            target = logits[positive].sum() if use_positive_only and positive.any() else logits.sum()
            target.backward()
        if self.gradients is None:
            raise RuntimeError("No gradients reached the target layer.")

        grads = self.gradients.abs() if use_abs_gradients else self.gradients
        weights = grads.mean(dim=(2, 3), keepdim=True)  # one weight per channel
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 1e-8 else torch.zeros_like(cam)
        return cam.cpu().numpy(), prob[0, 0].detach().cpu().numpy()


def run_gradcam(checkpoint: str | Path | None = None, cfg: dict | None = None,
                overrides: Iterable[str] = ()) -> list[Path]:
    """Grad-CAM figures for tumor slices of one split -> results/<run_name>/gradcam[_abs][_<layer>]/*.png."""
    checkpoint = checkpoint or checkpoint_path(cfg)
    model, cfg = load_checkpoint(checkpoint, cfg)
    cfg = apply_overrides(cfg, overrides)
    model.to(get_device(cfg["device"]))
    g, pp = cfg["gradcam"], cfg["postprocess"]

    dataset = build_dataset(cfg, g["split"])
    # one folder per variant, so comparing settings does not overwrite figures
    folder = "gradcam" + ("_abs" if g["use_abs_gradients"] else "")
    folder += "" if g["target_layer"] == "auto" else f"_{g['target_layer']}"
    out_dir = resolve_path(cfg["paths"]["results_dir"]) / cfg["run_name"] / folder
    saved = []
    with GradCAM(model, get_target_layer(model, g["target_layer"])) as cam:
        for idx in select_samples(dataset.df, g["n_samples"], seed=cfg["seed"]):
            row = dataset.df.iloc[idx]
            heatmap, prob = cam(dataset[idx][0], g["use_positive_only"], g["use_abs_gradients"], pp["threshold"])
            image, mask = dataset.raw(idx)
            pred = binarize(prob, pp["threshold"], pp["min_area"])
            name = f"{row['patient']}_{row['slice_num']}"
            fig = viz.plot_gradcam(image, heatmap, mask, pred, title=f"{cfg['run_name']} | {name}")
            saved.append(viz.save_figure(fig, out_dir / f"{name}.png"))
    return saved
