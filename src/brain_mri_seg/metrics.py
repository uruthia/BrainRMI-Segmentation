"""Segmentation metrics accumulated over a whole split."""

from __future__ import annotations

import torch


class SegmentationMeter:
    """Counts pixels over many batches, then computes the metrics once.

    A pixel is predicted as tumor when sigmoid(logit) > threshold.
      dice          = 2TP / (2TP + FP + FN)
      iou           = TP / (TP + FP + FN)
      pixel_acc     = (TP + TN) / all pixels
      detection_acc = share of slices where "some tumor predicted" matches "some tumor in the mask"
    These are computed on the summed counts, so they are not comparable with the
    per-batch averages reported by the original notebooks.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.tp = self.fp = self.fn = self.tn = 0
        self.slices = self.slices_correct = 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        pred = torch.sigmoid(logits) > self.threshold
        truth = target > 0.5
        self.tp += (pred & truth).sum().item()
        self.fp += (pred & ~truth).sum().item()
        self.fn += (~pred & truth).sum().item()
        self.tn += (~pred & ~truth).sum().item()
        pred_any = pred.flatten(1).any(dim=1)
        truth_any = truth.flatten(1).any(dim=1)
        self.slices += len(pred_any)
        self.slices_correct += (pred_any == truth_any).sum().item()

    def compute(self) -> dict[str, float]:
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        errors = tp + fp + fn
        return {
            "dice": 2 * tp / (2 * tp + fp + fn) if errors else 1.0,
            "iou": tp / errors if errors else 1.0,
            "pixel_acc": (tp + tn) / (errors + tn) if self.slices else 0.0,
            "detection_acc": self.slices_correct / self.slices if self.slices else 0.0,
        }
