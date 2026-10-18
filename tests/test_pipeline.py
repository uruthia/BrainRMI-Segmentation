import json
from pathlib import Path

import pytest
import torch

from brain_mri_seg.data import build_loader, load_split
from brain_mri_seg.engine import run_evaluation, run_training
from brain_mri_seg.gradcam import GradCAM, run_gradcam
from brain_mri_seg.models import build_model, checkpoint_path, get_target_layer, load_checkpoint, save_checkpoint


def test_splits_are_patient_level(data_cfg):
    data_cfg["data"]["limit"] = None
    splits = {s: load_split(data_cfg, s) for s in ("train", "val", "test")}
    assert [len(df) for df in splits.values()] == [1988, 646, 523]
    patients = {s: set(df["patient"]) for s, df in splits.items()}
    assert [len(p) for p in patients.values()] == [77, 16, 17]
    assert not (patients["train"] & patients["val"] or patients["train"] & patients["test"]
                or patients["val"] & patients["test"])
    for df in splits.values():
        assert all(Path(p).is_file() for p in df["image_path"]) and all(Path(p).is_file() for p in df["mask_path"])


@pytest.mark.parametrize("split,train", [("train", True), ("val", False)])
def test_loader_batches(data_cfg, split, train):
    images, masks = next(iter(build_loader(data_cfg, split, train=train)))
    assert images.shape == (4, 3, 128, 128) and images.dtype == torch.float32
    assert 0 <= images.min() and images.max() <= 1
    assert masks.shape == (4, 1, 128, 128)
    assert set(masks.unique().tolist()) <= {0.0, 1.0}


def test_forward_backward(cfg):
    model = build_model(cfg, pretrained=False)
    logits = model(torch.rand(2, 3, 64, 64))
    assert logits.shape == (2, 1, 64, 64)
    logits.mean().backward()
    assert any(p.grad is not None for p in model.parameters())


def test_checkpoint_round_trip_in_both_formats(cfg, tmp_path):
    model = build_model(cfg, pretrained=False).eval()
    x = torch.rand(1, 3, 64, 64)
    save_checkpoint(tmp_path / "new.pth", model, cfg, epoch=3, metrics={"loss": 0.5})
    loaded, loaded_cfg = load_checkpoint(tmp_path / "new.pth")
    assert loaded_cfg["model"] == cfg["model"]
    torch.testing.assert_close(loaded(x), model(x))

    torch.save(model.state_dict(), tmp_path / "old.pth")  # what the original notebooks saved
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path / "old.pth")
    loaded, _ = load_checkpoint(tmp_path / "old.pth", cfg)
    torch.testing.assert_close(loaded(x), model(x))


@pytest.mark.parametrize("encoder", ["resnet34", "efficientnet-b2"])
@pytest.mark.parametrize("use_abs", [False, True])
def test_gradcam_heatmap(cfg, encoder, use_abs):
    cfg["model"]["encoder"] = encoder
    model = build_model(cfg, pretrained=False).eval()
    layer = get_target_layer(model)
    with GradCAM(model, layer) as cam:
        heatmap, prob = cam(torch.rand(3, 64, 64), use_abs_gradients=use_abs)
    assert heatmap.shape == prob.shape == (64, 64)
    assert heatmap.min() >= 0 and heatmap.max() <= 1
    assert not layer._forward_hooks  # hooks removed on exit


def test_train_evaluate_gradcam_end_to_end(data_cfg):
    cfg = data_cfg
    cfg["data"]["img_size"] = 64
    cfg["training"]["epochs"] = 2
    cfg["evaluation"]["n_prediction_samples"] = 2
    cfg["gradcam"]["n_samples"] = 2
    best = run_training(cfg)
    run_dir = Path(cfg["paths"]["results_dir"]) / cfg["run_name"]
    assert checkpoint_path(cfg).is_file()
    assert {"config.yaml", "history.csv", "curves.png"} <= {p.name for p in run_dir.iterdir()}
    assert best["epoch"] in (1, 2)

    report = run_evaluation(cfg=cfg)
    assert json.loads((run_dir / "metrics_test.json").read_text())["slices"] == report["slices"] == 8
    assert 0 <= report["dice"] <= 1

    assert all(p.is_file() for p in run_gradcam(cfg=cfg))
