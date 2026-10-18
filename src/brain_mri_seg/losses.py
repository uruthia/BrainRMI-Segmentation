"""Loss functions."""

import torch
from torch import nn


class BCEDiceLoss(nn.Module):
    """Binary cross-entropy on logits + (1 - soft Dice), Dice computed per image then averaged.

    Same loss as the original project. On slices with an empty mask the soft Dice is
    about 0 whatever the prediction, so those slices always add about 1 to the Dice term.
    """

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        intersection = (prob * target).sum(dim=(2, 3))
        dice = (2 * intersection + self.smooth) / (prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + self.smooth)
        return self.bce(logits, target) + (1 - dice.mean())
