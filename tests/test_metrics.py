import pytest
import torch

from brain_mri_seg.losses import BCEDiceLoss
from brain_mri_seg.metrics import SegmentationMeter


def confident_logits(pred: torch.Tensor) -> torch.Tensor:
    return torch.where(pred.bool(), 10.0, -10.0)


TARGET = torch.tensor([1.0, 0.0, 1.0, 0.0]).view(1, 1, 2, 2)
PRED = torch.tensor([1.0, 1.0, 0.0, 0.0]).view(1, 1, 2, 2)  # TP=1, FP=1, FN=1, TN=1


def test_metrics_from_known_counts():
    meter = SegmentationMeter()
    meter.update(confident_logits(PRED), TARGET)
    m = meter.compute()
    assert m["dice"] == pytest.approx(0.5)
    assert m["iou"] == pytest.approx(1 / 3)
    assert m["pixel_acc"] == pytest.approx(0.5)
    assert m["detection_acc"] == 1.0


def test_threshold_applies_to_probabilities_not_logits():
    # logit 0.3 = probability 0.57, so tumor at threshold 0.5 (the old notebooks thresholded the logit)
    meter = SegmentationMeter(threshold=0.5)
    meter.update(torch.full((1, 1, 1, 1), 0.3), torch.ones(1, 1, 1, 1))
    assert meter.compute()["dice"] == 1.0


def test_counts_accumulate_over_batches():
    once, twice = SegmentationMeter(), SegmentationMeter()
    once.update(confident_logits(PRED), TARGET)
    twice.update(confident_logits(PRED), TARGET)
    twice.update(confident_logits(PRED), TARGET)
    assert once.compute() == pytest.approx(twice.compute())


def test_detection_accuracy_on_empty_slices():
    pred = torch.zeros(2, 1, 4, 4)
    pred[1, 0, 0, 0] = 1  # second slice: a false positive
    meter = SegmentationMeter()
    meter.update(confident_logits(pred), torch.zeros(2, 1, 4, 4))
    assert meter.compute()["detection_acc"] == 0.5


def test_loss_prefers_better_predictions():
    target = torch.zeros(2, 1, 8, 8)
    target[:, :, 2:6, 2:6] = 1
    loss = BCEDiceLoss()
    good, bad = loss(confident_logits(target), target), loss(confident_logits(1 - target), target)
    assert torch.isfinite(good) and good < bad
