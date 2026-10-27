import numpy as np
import pandas as pd

from brain_mri_seg.baselines import brain_mask, run_threshold_baseline, thresholds, volume_scores
from brain_mri_seg.data import load_split


def _head(n: int = 4, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic FLAIR volume: a bright scalp ring, a dark skull, a grey brain with a bright lesion; and the lesion."""
    yy, xx = np.mgrid[:size, :size]
    r = np.hypot(yy - size / 2, xx - size / 2)
    rng = np.random.default_rng(0)
    lesion = np.hypot(yy - 50, xx - 70) < 8
    slices = []
    for _ in range(n):
        image = np.where(r < 45, 90, 0) + np.where((r >= 50) & (r < 56), 220, 0) + lesion * 80
        slices.append(np.clip(image + rng.normal(0, 4, image.shape), 0, 255).astype(np.uint8))
    return np.stack(slices), lesion


def test_brain_mask_keeps_the_brain_and_drops_the_scalp():
    flair, lesion = _head()
    mask = brain_mask(flair[0], flair.max())
    size = flair.shape[1]
    assert mask[size // 2, size // 2] and mask[lesion].all()
    assert not mask[size // 2, size // 2 + 53]  # scalp ring
    assert not mask[0, 0]


def test_zscore_threshold_finds_the_bright_lesion():
    flair, lesion = _head()
    scores = volume_scores(flair)
    pred = scores[0] > 2.0
    dice = 2 * (pred & lesion).sum() / (pred.sum() + lesion.sum())
    assert dice > 0.9
    assert np.isneginf(scores[0, 0, 0])


def test_threshold_grid_and_empty_volume(cfg):
    grid = thresholds(cfg)
    assert grid[0] == 0.0 and grid[-1] == 4.0 and len(grid) == 41
    assert np.isneginf(volume_scores(np.zeros((1, 8, 8), np.uint8))).all()


def test_threshold_baseline_end_to_end(data_cfg):
    cfg = data_cfg
    cfg.update(run_name="threshold_zscore")
    cfg["data"]["limit"] = None
    cfg["evaluation"].update(n_prediction_samples=1, bootstrap=10)
    report = run_threshold_baseline(cfg)
    run_dir = f"{cfg['paths']['results_dir']}/{cfg['run_name']}"
    counts = pd.read_csv(f"{run_dir}/per_slice_test.csv")
    expected = load_split(cfg, "test")[["patient", "slice_num"]]
    assert counts[["patient", "slice_num"]].equals(expected)
    assert 0.0 <= report["postprocess"]["threshold"] <= 4.0 and 0 <= report["dice"] <= 1
