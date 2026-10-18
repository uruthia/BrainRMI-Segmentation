import numpy as np
import pandas as pd
import pytest
import torch

from brain_mri_seg.calibration import best_postprocess, sweep
from brain_mri_seg.engine import EarlyStopping
from brain_mri_seg.losses import BCEDiceLoss
from brain_mri_seg.metrics import SegmentationMeter, binarize, bootstrap_ci, compute_metrics, per_patient


def confident_logits(pred: torch.Tensor) -> torch.Tensor:
    return torch.where(pred.bool(), 10.0, -10.0)


TARGET = torch.tensor([1.0, 0.0, 1.0, 0.0]).view(1, 1, 2, 2)
PRED = torch.tensor([1.0, 1.0, 0.0, 0.0]).view(1, 1, 2, 2).bool()  # TP=1, FP=1, FN=1, TN=1


def test_metrics_from_known_counts():
    meter = SegmentationMeter()
    meter.update(PRED, TARGET)
    m = meter.compute()
    assert m["dice"] == pytest.approx(0.5)
    assert m["iou"] == pytest.approx(1 / 3)
    assert m["pixel_acc"] == pytest.approx(0.5)
    assert m["detection_acc"] == 1.0
    assert m["tumor_dice"] == pytest.approx(0.5)


def test_counts_accumulate_over_batches():
    once, twice = SegmentationMeter(), SegmentationMeter()
    once.update(PRED, TARGET)
    twice.update(PRED, TARGET)
    twice.update(PRED, TARGET)
    a, b = once.compute(), twice.compute()
    assert all(a[k] == pytest.approx(b[k], nan_ok=True) for k in a)


def test_empty_slices():
    pred = torch.zeros(2, 1, 4, 4, dtype=torch.bool)
    pred[1, 0, 0, 0] = True  # second slice: a false positive
    meter = SegmentationMeter()
    meter.update(pred, torch.zeros(2, 1, 4, 4))
    m = meter.compute()
    assert m["detection_acc"] == 0.5 and m["empty_fp_rate"] == 0.5
    assert np.isnan(m["tumor_dice"])


def test_binarize_removes_small_components():
    prob = np.zeros((8, 8))
    prob[0, 0] = 0.9            # 1-pixel blob
    prob[4:7, 4:7] = 0.9        # 9-pixel blob
    assert binarize(prob, 0.5).sum() == 10
    assert binarize(prob, 0.5, min_area=4).sum() == 9
    assert binarize(torch.tensor(prob)[None, None], 0.5, min_area=4).shape == (1, 1, 8, 8)


def test_per_patient_and_bootstrap():
    counts = pd.DataFrame({"tp": [1, 0, 2, 2], "fp": [1, 0, 0, 0], "fn": [0, 0, 0, 2], "tn": [2, 4, 2, 0]})
    patients = ["a", "a", "b", "b"]
    table = per_patient(counts, patients).set_index("patient")
    assert table.loc["a", "dice"] == pytest.approx(2 / 3) and table.loc["b", "slices"] == 2
    ci = bootstrap_ci(counts, patients, n=50, seed=0)
    dice = compute_metrics(counts)["dice"]
    assert ci["dice"][0] <= dice <= ci["dice"][1]
    assert ci == bootstrap_ci(counts, patients, n=50, seed=0)  # reproducible


def test_calibration_finds_the_right_postprocessing():
    probs = np.zeros((2, 16, 16), dtype=np.float32)
    masks = np.zeros((2, 16, 16), dtype=bool)
    masks[0, 4:10, 4:10] = True
    probs[0, 4:10, 4:10] = 0.35      # the tumor is only found below 0.4
    probs[1, 0:2, 0:2] = 0.8         # a 4-pixel false positive on an empty slice
    table = sweep(probs, masks, thresholds=[0.3, 0.5], min_areas=[0, 8])
    assert len(table) == 4
    assert best_postprocess(table) == {"threshold": 0.3, "min_area": 8}
    assert table["dice"].max() == pytest.approx(1.0)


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


@pytest.mark.parametrize("mode,values,best_epoch", [("min", [3, 2, 2.5, 1], 4), ("max", [0.1, 0.5, 0.4, 0.3], 2)])
def test_early_stopping_modes(mode, values, best_epoch):
    stopper = EarlyStopping(patience=2, mode=mode)
    best = [epoch for epoch, v in enumerate(values, 1) if stopper.step(v)][-1]
    assert best == best_epoch
    assert stopper.stop == (mode == "max")
