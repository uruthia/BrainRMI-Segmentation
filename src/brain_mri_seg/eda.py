"""Exploration of the dataset: every slice on disk, and the figures of notebooks/01_data_exploration.ipynb."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .visualization import (BLUE, INK, ORANGE, SURFACE, bar_labels, draw_outlines, outline_legend, show_mri, styled,
                            y_grid)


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


def sequences(image_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """The three MRI sequences of a slice (OpenCV reads the channels in reverse order)."""
    return {"pre-contrast": image_bgr[..., 2], "FLAIR": image_bgr[..., 1], "post-contrast": image_bgr[..., 0]}



@styled
def plot_class_balance(counts: pd.DataFrame, title: str = "Tumor vs non-tumor slices"):
    """Grouped bars. `counts`: one row per group (e.g. split), columns "non-tumor" and "tumor"."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(counts))
    width = 0.32
    for offset, column, color in ((-0.5, "non-tumor", BLUE), (0.5, "tumor", ORANGE)):
        # the small gap between the two bars of a group is the surface showing through
        bars = ax.bar(x + offset * (width + 0.02), counts[column], width, color=color, label=column)
        bar_labels(ax, bars)
    ax.set_xticks(x, counts.index)
    ax.set_ylabel("slices")
    ax.set_title(title)
    y_grid(ax)
    ax.legend(loc="upper right")
    return fig


def _count_bars(ax, series: pd.Series, title: str):
    counts = series.map(lambda v: "n/a" if pd.isna(v) else str(int(v))).value_counts().sort_index()
    bars = ax.bar(counts.index, counts.values, width=0.5, color=BLUE)
    bar_labels(ax, bars)
    ax.set_title(title)
    ax.set_ylabel("patients")
    y_grid(ax)


@styled
def plot_demographics(patients: pd.DataFrame):
    """Per-patient gender, race, ethnicity (codes as stored in data.csv) and age at diagnosis."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    _count_bars(axes[0, 0], patients["gender"], "Gender (code)")
    _count_bars(axes[0, 1], patients["race"], "Race (code)")
    _count_bars(axes[1, 0], patients["ethnicity"], "Ethnicity (code)")
    ages = patients["age_at_initial_pathologic"].dropna()
    axes[1, 1].hist(ages, bins=15, color=BLUE, rwidth=0.9)
    axes[1, 1].set_title("Age at initial pathologic diagnosis")
    axes[1, 1].set_xlabel("years")
    axes[1, 1].set_ylabel("patients")
    y_grid(axes[1, 1])
    fig.suptitle(f"Patients (n = {len(patients)})", color=INK)
    fig.tight_layout()
    return fig


@styled
def plot_age_by_gender(patients: pd.DataFrame):
    """Box plot of the age at diagnosis per gender code (one point per patient)."""
    df = patients.dropna(subset=["gender", "age_at_initial_pathologic"])
    groups = sorted(df["gender"].unique())
    data = [df.loc[df["gender"] == g, "age_at_initial_pathologic"] for g in groups]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot(
        data,
        tick_labels=[f"{int(g)} (n={len(d)})" for g, d in zip(groups, data)],
        widths=0.4,
        patch_artist=True,
        boxprops={"facecolor": "#cde2fb", "edgecolor": BLUE},
        medianprops={"color": INK, "linewidth": 2},
        whiskerprops={"color": BLUE},
        capprops={"color": BLUE},
        flierprops={"markerfacecolor": BLUE, "markeredgecolor": SURFACE, "markersize": 6},
    )
    ax.set_xlabel("gender (code)")
    ax.set_ylabel("age (years)")
    ax.set_title("Age at diagnosis by gender")
    y_grid(ax)
    return fig


@styled
def plot_sequences(image_bgr: np.ndarray, mask: np.ndarray, title: str = ""):
    """The three MRI sequences of one slice, plus FLAIR with the tumor outline."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, (name, channel) in zip(axes, sequences(image_bgr).items()):
        ax.imshow(channel, cmap="gray", vmin=0, vmax=255)
        ax.set_title(name)
        ax.axis("off")
    show_mri(axes[3], image_bgr, "FLAIR + mask")
    draw_outlines(axes[3], mask)
    outline_legend(axes[3], with_prediction=False)
    fig.suptitle(title, color=INK)
    return fig


@styled
def plot_samples(images: list[np.ndarray], masks: list[np.ndarray], titles: list[str], ncols: int = 4):
    """A grid of slices (FLAIR) with their tumor outlines."""
    nrows = int(np.ceil(len(images) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3.1 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, mask, title in zip(axes.flat, images, masks, titles):
        show_mri(ax, image, title)
        draw_outlines(ax, mask)
    outline_legend(axes[-1, 0], with_prediction=False)
    fig.tight_layout()
    return fig
