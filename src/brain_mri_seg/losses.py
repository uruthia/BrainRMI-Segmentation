"""Loss functions."""

import torch
from torch import nn


class BCEDiceLoss(nn.Module):
    """Binary cross-entropy on logits + (1 - soft Dice), with the Dice computed over the whole batch.

    A per-image Dice would be about 0 on every slice with an empty mask, whatever the
    prediction, so those slices would add a constant instead of a signal. Summing over the
    batch counts the false positives of empty slices in the denominator instead.

    `dice_weight` scales the Dice term (1.0 = the plain sum).
    """

    def __init__(self, smooth: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.smooth = smooth
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        intersection = (prob * target).sum()
        dice = (2 * intersection + self.smooth) / (prob.sum() + target.sum() + self.smooth)
        return self.bce(logits, target) + self.dice_weight * (1 - dice)


def build_loss(train_cfg: dict) -> BCEDiceLoss:
    """The loss of cfg["training"]["loss"] (configs of older checkpoints have none: the defaults)."""
    return BCEDiceLoss(**(train_cfg.get("loss") or {}))
