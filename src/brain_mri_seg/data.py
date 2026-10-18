"""Split CSVs, slice preprocessing, augmentations and DataLoaders."""

from __future__ import annotations

import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

from .config import resolve_path


def data_root(cfg: dict) -> Path:
    root = resolve_path(cfg["paths"]["data_root"])
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset not found at {root}. Download it as described in data/README.md, "
            "or point paths.data_root to where it is."
        )
    return root


def load_split(cfg: dict, split: str) -> pd.DataFrame:
    """Rows of one split CSV (train/val/test) with absolute image and mask paths.

    With data.limit set, a random subset of that many rows is returned (for quick runs).
    """
    csv_path = resolve_path(cfg["paths"]["splits_dir"]) / cfg["data"]["split_csvs"][split]
    df = pd.read_csv(csv_path)
    root = data_root(cfg)
    df["image_path"] = [str(root / p) for p in df["image_path"]]
    df["mask_path"] = [str(root / p) for p in df["mask_path"]]
    limit = cfg["data"]["limit"]
    if limit is not None and limit < len(df):
        df = df.sample(n=limit, random_state=cfg["seed"]).reset_index(drop=True)
    return df


def discover_slices(root: str | Path) -> pd.DataFrame:
    """Every image/mask pair in the dataset folder, with the patient id and whether the mask has tumor."""
    rows = []
    for mask_path in sorted(Path(root).glob("*/*_mask.tif")):
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        rows.append({
            "patient": mask_path.parent.name,
            "image_path": str(mask_path.with_name(mask_path.name.replace("_mask.tif", ".tif"))),
            "mask_path": str(mask_path),
            "has_tumor": bool(mask.max() > 0),
        })
    return pd.DataFrame(rows)


def select_samples(df: pd.DataFrame, n: int, seed: int = 0, tumor_only: bool = True) -> list[int]:
    """Row indices of `n` random slices, by default only slices whose mask contains tumor."""
    candidates = df.index[df["diagnosis"] == 1] if tumor_only else df.index
    rng = np.random.default_rng(seed)
    picked = rng.choice(candidates, size=min(n, len(candidates)), replace=False)
    return sorted(int(i) for i in picked)


def load_slice(image_path: str | Path, mask_path: str | Path, img_size: int) -> tuple[np.ndarray, np.ndarray]:
    """One MRI slice and its mask, resized to img_size x img_size.

    OpenCV channel order (BGR) is kept, as in the original training. When resizing, both
    are resized bilinearly and the mask is binarised at half intensity.
    Returns a uint8 image (H, W, 3) and a uint8 mask (H, W) with values {0, 1}.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise FileNotFoundError(f"Could not read {image_path} or {mask_path}")
    if image.shape[:2] != (img_size, img_size):
        size = (img_size, img_size)
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR)
    return image, (mask > 127).astype(np.uint8)


def normalization(cfg: dict) -> tuple[tuple, tuple]:
    """Mean and std (per channel, for [0, 1] inputs) that the encoder weights were trained with.

    Without pretrained weights, or with data.normalize off, the image is only scaled to [0, 1].
    """
    weights = cfg["model"]["encoder_weights"]
    if not cfg["data"]["normalize"] or weights is None:
        return (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    params = smp.encoders.get_preprocessing_params(cfg["model"]["encoder"], weights)
    return tuple(params["mean"]), tuple(params["std"])


def build_transforms(cfg: dict, train: bool) -> A.Compose:
    """Training: light geometric and intensity augmentation. Then, for every split: normalisation and tensor conversion."""
    steps = []
    if train:
        aug = cfg["data"]["augment"]
        shift, scale = aug["affine"]["shift"], aug["affine"]["scale"]
        steps += [
            A.Rotate(limit=aug["rotate"]["limit"], border_mode=cv2.BORDER_CONSTANT, p=aug["rotate"]["p"]),
            A.Affine(  # the original ShiftScaleRotate(rotate_limit=0), which albumentations 2 deprecates
                scale=(1 - scale, 1 + scale),
                translate_percent=(-shift, shift),
                rotate=0,
                keep_ratio=True,
                border_mode=cv2.BORDER_CONSTANT,
                p=aug["affine"]["p"],
            ),
            A.HorizontalFlip(p=aug["hflip_p"]),
            A.RandomBrightnessContrast(p=aug["brightness_contrast_p"]),
        ]
    mean, std = normalization(cfg)
    steps += [A.Normalize(mean=mean, std=std, max_pixel_value=255.0), ToTensorV2()]
    return A.Compose(steps, seed=cfg["seed"])


class BrainMRIDataset(Dataset):
    """MRI slices of one split.

    Items are float tensors: the normalised image (3, H, W) and the mask (1, H, W) in {0, 1}.
    With cache=True every slice is decoded once, into tensors that DataLoader workers share.
    """

    def __init__(self, df: pd.DataFrame, img_size: int, transform: A.Compose | None = None, cache: bool = False):
        self.df = df.reset_index(drop=True)
        self.img_size = img_size
        self.transform = transform
        self._images = self._masks = None
        if cache and len(self.df):
            pairs = [load_slice(i, m, img_size) for i, m in zip(self.df["image_path"], self.df["mask_path"])]
            self._images = torch.from_numpy(np.stack([p[0] for p in pairs])).share_memory_()
            self._masks = torch.from_numpy(np.stack([p[1] for p in pairs])).share_memory_()

    def __len__(self) -> int:
        return len(self.df)

    def raw(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        """The slice without augmentation or normalisation: uint8 BGR image and {0, 1} mask (for plots)."""
        if self._images is not None:
            # copies, so a transform that works in place cannot change the cache
            return self._images[idx].numpy().copy(), self._masks[idx].numpy().copy()
        row = self.df.iloc[idx]
        return load_slice(row["image_path"], row["mask_path"], self.img_size)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self.raw(idx)
        if self.transform is None:
            return torch.from_numpy(image).permute(2, 0, 1).float() / 255.0, torch.from_numpy(mask)[None].float()
        out = self.transform(image=image, mask=mask)
        return out["image"].float(), out["mask"].unsqueeze(0).float()


def seed_worker(worker_id: int) -> None:
    """Give every DataLoader worker its own augmentation seed.

    albumentations ignores the global seeds, so each worker's copy of the transform is
    reseeded from the (per-worker) torch seed.
    """
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(0)  # avoid oversubscribing the CPU with OpenCV threads in every worker
    transform = torch.utils.data.get_worker_info().dataset.transform
    if transform is not None:
        transform.set_random_seed(seed)


def build_dataset(cfg: dict, split: str, train: bool = False) -> BrainMRIDataset:
    d = cfg["data"]
    return BrainMRIDataset(load_split(cfg, split), d["img_size"], build_transforms(cfg, train), cache=d["cache"])


def build_loader(cfg: dict, split: str, train: bool = False) -> DataLoader:
    """DataLoader for one split; `train=True` turns on augmentation and shuffling."""
    workers = cfg["data"]["num_workers"]
    return DataLoader(
        build_dataset(cfg, split, train),
        batch_size=cfg["training"]["batch_size"],
        shuffle=train,
        num_workers=workers,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(cfg["seed"]),
        persistent_workers=workers > 0,
        pin_memory=torch.cuda.is_available(),
    )
