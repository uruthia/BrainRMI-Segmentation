import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from brain_mri_seg.compare import compare_runs, comparison_markdown, verdict
from brain_mri_seg.evaluation import predict_split, run_ensemble_evaluation, run_evaluation
from brain_mri_seg.metrics import paired_bootstrap
from brain_mri_seg.models import build_model, checkpoint_path, save_checkpoint
from brain_mri_seg.training import run_training


def test_flip_tta_is_a_no_op_for_a_flip_equivariant_model():
    torch.manual_seed(0)
    model = nn.Conv2d(3, 1, kernel_size=1)  # acts on every pixel alone, so flipping commutes with it
    loader = DataLoader(TensorDataset(torch.rand(4, 3, 16, 16), torch.zeros(4, 1, 16, 16)), batch_size=2)
    plain, masks, _ = predict_split(model, loader, "cpu")
    tta, _, _ = predict_split(model, loader, "cpu", tta=True)
    np.testing.assert_allclose(plain.astype(np.float32), tta.astype(np.float32), atol=1e-3)
    assert plain.shape == masks.shape == (4, 16, 16)

    model = nn.Conv2d(3, 1, kernel_size=(1, 3), padding=(0, 1))  # not flip-equivariant
    tta, _, _ = predict_split(model, loader, "cpu", tta=True)
    assert not np.allclose(plain, tta)


def _counts_with_dice(dice_per_patient):
    """Per-slice counts with one tumor slice per patient whose Dice is given."""
    rows = []
    for d in dice_per_patient:
        tp = int(round(100 * d))  # 2tp / (2tp + fp + fn) = tp / 100 with fp = fn = 100 - tp
        rows.append({"tp": tp, "fp": 100 - tp, "fn": 100 - tp, "tn": 1000})
    return pd.DataFrame(rows)


def test_paired_bootstrap():
    patients = [f"p{i}" for i in range(10)]
    a = _counts_with_dice(np.linspace(0.6, 0.9, 10))
    same = paired_bootstrap(a, a.copy(), patients, n=50)
    assert same["dice"]["diff"] == 0 and same["dice"]["ci95"] == [0.0, 0.0]
    better = paired_bootstrap(a, _counts_with_dice(np.linspace(0.6, 0.9, 10) + 0.05), patients, n=50)
    assert better["dice"]["diff"] > 0 and better["dice"]["ci95"][0] > 0
    assert verdict(*better["dice"]["ci95"]) == "better" and verdict(-0.01, 0.02) == "within noise"
    with pytest.raises(ValueError):
        paired_bootstrap(a, a.iloc[:5], patients, n=5)


def test_compare_runs(tmp_path):
    for run, dice in [("base", 0.7), ("good", 0.8)]:
        counts = _counts_with_dice([dice] * 4).assign(patient=["a", "a", "b", "c"], slice_num=[1, 2, 1, 1])
        (tmp_path / run).mkdir()
        counts.sample(frac=1, random_state=0).to_csv(tmp_path / run / "per_slice_test.csv", index=False)  # any order
    table = compare_runs(tmp_path, "base", ["good"], n=20)
    assert table["run"].tolist() == ["base", "good"]
    assert table.loc[0, "d_dice"] == 0 and table.loc[1, "d_dice"] > 0
    assert "better" in comparison_markdown(table)

    other = _counts_with_dice([0.8] * 3).assign(patient=["a", "a", "b"], slice_num=[1, 2, 1])
    (tmp_path / "fewer").mkdir()
    other.to_csv(tmp_path / "fewer" / "per_slice_test.csv", index=False)
    with pytest.raises(ValueError, match="same test slices"):
        compare_runs(tmp_path, "base", ["fewer"], n=5)


def test_ensemble_refuses_to_evaluate_on_its_calibration_split(cfg, tmp_path):
    save_checkpoint(tmp_path / "m.pth", build_model(cfg, pretrained=False), cfg, epoch=1, metrics={})
    with pytest.raises(ValueError, match="calibrated on val"):
        run_ensemble_evaluation([tmp_path / "m.pth"], "ens", split="val")


def test_tta_ensemble_end_to_end(tiny_cfg):
    cfg = tiny_cfg
    run_training(cfg)
    run_evaluation(cfg=cfg)
    ckpt = checkpoint_path(cfg)
    results = Path(cfg["paths"]["results_dir"])

    report = run_ensemble_evaluation([ckpt, ckpt], "ens", tta=True)
    assert report["tta"] and report["slices"] == 8 and 0 <= report["dice"] <= 1
    assert {"calibration.csv", "metrics_test.json", "per_patient_test.csv", "per_slice_test.csv"} <= {
        p.name for p in (results / "ens").iterdir()}
    assert json.loads((results / "ens" / "metrics_test.json").read_text())["checkpoints"]

    table = compare_runs(results, cfg["run_name"], ["ens"], n=10)
    assert len(table) == 2

