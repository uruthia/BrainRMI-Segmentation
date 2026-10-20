import pytest

from brain_mri_seg.config import load_config, parse_value, project_root, resolve_path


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


def _experiment(tmp_path, body: str):
    path = tmp_path / "experiment.yaml"
    path.write_text(f"base: {resolve_path('configs/default.yaml')}\n{body}")
    return path


def test_typo_in_a_config_file_is_rejected(tmp_path):
    with pytest.raises(KeyError, match="'traning'"):
        load_config(_experiment(tmp_path, "traning: {lr: 3.0e-4}\n"))
    with pytest.raises(KeyError, match="training.learning_rate"):
        load_config(_experiment(tmp_path, "training: {learning_rate: 3.0e-4}\n"))
    # optimizer arguments are free, and a block that defaults to a dict may be switched off
    body = "training: {optimizer: {name: SGD, params: {momentum: 0.9}}, scheduler: null}\n"
    cfg = load_config(_experiment(tmp_path, body))
    assert cfg["training"]["optimizer"]["params"] == {"momentum": 0.9} and cfg["training"]["scheduler"] is None


def test_every_experiment_loads():
    for path in sorted(resolve_path("configs/experiments").glob("*.yaml")):
        load_config(path)


def test_circular_base_is_an_error(tmp_path):
    (tmp_path / "a.yaml").write_text("base: b.yaml\n")
    (tmp_path / "b.yaml").write_text("base: a.yaml\n")
    with pytest.raises(ValueError, match="Circular"):
        load_config(tmp_path / "a.yaml")


def test_paths_are_relative_to_the_repo(tmp_path):
    assert resolve_path("data/splits") == project_root() / "data" / "splits"
    assert resolve_path(tmp_path) == tmp_path


def test_scientific_notation_is_a_float():
    assert parse_value("1e-4") == pytest.approx(1e-4)
    assert parse_value("resnet34") == "resnet34"
