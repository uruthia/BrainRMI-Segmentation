import pytest
import torch

from brain_mri_seg.losses import BCEDiceLoss, build_loss


def confident_logits(pred: torch.Tensor) -> torch.Tensor:
    return torch.where(pred.bool(), 10.0, -10.0)


def test_loss_prefers_better_predictions():
    target = torch.zeros(2, 1, 8, 8)
    target[:, :, 2:6, 2:6] = 1
    loss = BCEDiceLoss()
    good, bad = loss(confident_logits(target), target), loss(confident_logits(1 - target), target)
    assert torch.isfinite(good) and good < bad


def test_loss_is_not_constant_on_empty_slices():
    # the old per-image Dice gave 1 on an empty mask even for a perfect prediction
    empty = torch.zeros(1, 1, 16, 16)
    perfect = BCEDiceLoss()(confident_logits(empty), empty)
    noisy = BCEDiceLoss()(confident_logits(torch.rand(1, 1, 16, 16) > 0.5), empty)
    assert perfect < 0.05 and noisy > 0.5


def test_dice_weight_scales_only_the_dice_term():
    logits, target = torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 4)
    target[..., :2, :] = 1
    base, double, none = BCEDiceLoss(), BCEDiceLoss(dice_weight=2.0), BCEDiceLoss(dice_weight=0.0)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    assert none(logits, target) == pytest.approx(bce.item())
    assert double(logits, target) - none(logits, target) == pytest.approx(2 * (base(logits, target) - none(logits, target)))


def test_build_loss_reads_the_config():
    assert build_loss({"loss": {"dice_weight": 2.0}}).dice_weight == 2.0
    assert build_loss({}).dice_weight == 1.0  # configs of older checkpoints have no loss block
