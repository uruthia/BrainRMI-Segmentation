import pytest

from brain_mri_seg.config import load_config, resolve_path


@pytest.fixture
def cfg(tmp_path):
    """Default config made small and offline: CPU, no pretrained download, outputs in tmp_path."""
    return load_config("configs/default.yaml", [
        "device=cpu",
        "data.num_workers=0",
        "data.limit=8",
        "training.batch_size=4",
        "model.encoder_weights=null",
        "wandb.mode=disabled",
        f"paths.models_dir={tmp_path / 'models'}",
        f"paths.results_dir={tmp_path / 'results'}",
    ])


@pytest.fixture
def data_cfg(cfg):
    """Same as `cfg`, but skips the test when the dataset has not been downloaded."""
    if not resolve_path(cfg["paths"]["data_root"]).is_dir():
        pytest.skip("dataset not downloaded (see data/README.md)")
    return cfg


@pytest.fixture
def tiny_cfg(data_cfg):
    """`data_cfg` for quick end-to-end runs: 64 px, one epoch, few bootstrap resamples, no figures."""
    data_cfg["data"]["img_size"] = 64
    data_cfg["training"]["epochs"] = 1
    data_cfg["evaluation"]["n_prediction_samples"] = 0
    data_cfg["evaluation"]["bootstrap"] = 10
    return data_cfg
