import pytest

from brain_mri_seg.config import expand_grid, load_config, parse_value, project_root, resolve_path


def test_experiment_inherits_defaults():
    cfg = load_config("configs/experiments/unet_efficientnet_b2.yaml")
    assert "base" not in cfg
    assert cfg["run_name"] == "unet_efficientnet_b2"
    assert cfg["model"] == {"arch": "Unet", "encoder": "efficientnet-b2", "encoder_weights": "imagenet"}
    assert cfg["training"]["lr"] == pytest.approx(1e-4)
    assert cfg["device"] == "auto"
    assert (cfg["wandb"]["entity"], cfg["wandb"]["project"]) == (None, "BrainTumor_segmentation")


def test_experiment_run_name_follows_overrides():
    # changing the encoder of an experiment must not overwrite the other model's checkpoint
    cfg = load_config("configs/experiments/unet_resnet34.yaml", ["model.encoder=efficientnet-b2"])
    assert cfg["run_name"] == "unet_efficientnet_b2"


def test_overrides_are_parsed():
    cfg = load_config("configs/default.yaml", [
        "training.lr=1e-3", "model.encoder_weights=null", "wandb.tags=[a, b]", "data.limit=16",
    ])
    assert isinstance(cfg["training"]["lr"], float) and cfg["training"]["lr"] == pytest.approx(1e-3)
    assert cfg["model"]["encoder_weights"] is None
    assert cfg["wandb"]["tags"] == ["a", "b"]
    assert cfg["data"]["limit"] == 16


def test_unknown_key_is_rejected():
    with pytest.raises(KeyError):
        load_config("configs/default.yaml", ["training.learning_rate=0.1"])
    with pytest.raises(ValueError):
        load_config("configs/default.yaml", ["training.lr"])


def test_default_run_name_follows_the_model():
    assert load_config("configs/default.yaml")["run_name"] == "unet_resnet34"
    assert load_config("configs/default.yaml", ["model.encoder=efficientnet-b2"])["run_name"] == "unet_efficientnet_b2"


def test_grid_expands_to_32_distinct_runs():
    runs = expand_grid(load_config("configs/grid_search.yaml"))
    assert len(runs) == 32
    assert len({r["run_name"] for r in runs}) == 32
    assert runs[0]["run_name"] == "grid_resnet34_batch_size8_lr0.001_SGD"
    assert all("grid" not in r and r["training"]["epochs"] == 8 and not r["calibration"]["enabled"] for r in runs)
    optimizers = {r["training"]["optimizer"].get("label", r["training"]["optimizer"]["name"]) for r in runs}
    assert optimizers == {"SGD", "SGD_Momentum", "RMSprop", "Adam"}


def test_paths_are_relative_to_the_repo(tmp_path):
    assert resolve_path("data/splits") == project_root() / "data" / "splits"
    assert resolve_path(tmp_path) == tmp_path


def test_scientific_notation_is_a_float():
    assert parse_value("1e-4") == pytest.approx(1e-4)
    assert parse_value("resnet34") == "resnet34"
