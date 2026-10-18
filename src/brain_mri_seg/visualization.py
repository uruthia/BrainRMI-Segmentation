"""Figures. Every plot function returns a matplotlib Figure; write it with save_figure().

Colour roles are fixed across all figures:
  - categories (train/val, non-tumor/tumor, ground truth/prediction): blue, then orange
  - magnitudes (tumor probability, Grad-CAM): one-hue blue ramp with a colour bar
MRI slices are shown as the FLAIR sequence in grayscale: the masks were drawn on it.
"""

from __future__ import annotations

import functools
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1 and 2 (colour-blind safe pair)
INK, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SEQUENTIAL = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"])
# overlays sit on a dark MRI, so relevance rises in opacity and lightness (transparent at 0)
_OVERLAY = LinearSegmentedColormap.from_list(
    "seq_blue_overlay", [(0.16, 0.47, 0.84, 0.0), (0.16, 0.47, 0.84, 0.5), (0.53, 0.71, 0.94, 0.9)]
)

_STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "round",
    "font.family": "sans-serif",
}


def _styled(plot_function):
    """Run a plot function with the house style (ticks and lines read the style when they are created)."""

    @functools.wraps(plot_function)
    def wrapper(*args, **kwargs):
        with plt.rc_context(_STYLE):
            fig = plot_function(*args, **kwargs)
            # the first plot of a Jupyter session switches interactive mode on; rc_context would
            # undo that on exit and later notebook cells would stop showing their figures
            interactive = matplotlib.is_interactive()
        matplotlib.interactive(interactive)
        return fig

    return wrapper


def save_figure(fig, path: str | Path, dpi: int = 150, close: bool = True) -> Path:
    """Write `fig` as PNG (parent folders are created). Keep it open with close=False in notebooks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig)
    return path


def flair(image_bgr: np.ndarray) -> np.ndarray:
    """The FLAIR sequence of a slice. Files store pre-contrast, FLAIR, post-contrast; FLAIR is the middle channel."""
    return image_bgr[..., 1]


def sequences(image_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """The three MRI sequences of a slice (OpenCV reads the channels in reverse order)."""
    return {"pre-contrast": image_bgr[..., 2], "FLAIR": image_bgr[..., 1], "post-contrast": image_bgr[..., 0]}


def _show_mri(ax, image_bgr, title=""):
    ax.imshow(flair(image_bgr), cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")


def _contours(ax, mask=None, pred=None):
    if mask is not None and mask.any():
        ax.contour(mask, levels=[0.5], colors=[BLUE], linewidths=1.5)
    if pred is not None and pred.any():
        ax.contour(pred, levels=[0.5], colors=[ORANGE], linewidths=1.5)


def _contour_legend(ax, with_prediction=True):
    handles = [Line2D([0], [0], color=BLUE, lw=2, label="ground truth")]
    if with_prediction:
        handles.append(Line2D([0], [0], color=ORANGE, lw=2, label="prediction"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, labelcolor=INK_SECONDARY)


def _bar_labels(ax, bars):
    ax.bar_label(bars, padding=2, fontsize=8, color=INK_SECONDARY)


@_styled
def plot_class_balance(counts: pd.DataFrame, title: str = "Tumor vs non-tumor slices"):
    """Grouped bars. `counts`: one row per group (e.g. split), columns "non-tumor" and "tumor"."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(counts))
    width = 0.32
    for offset, column, color in ((-0.5, "non-tumor", BLUE), (0.5, "tumor", ORANGE)):
        # the small gap between the two bars of a group is the surface showing through
        bars = ax.bar(x + offset * (width + 0.02), counts[column], width, color=color, label=column)
        _bar_labels(ax, bars)
    ax.set_xticks(x, counts.index)
    ax.set_ylabel("slices")
    ax.set_title(title)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    return fig


def _count_bars(ax, series: pd.Series, title: str):
    counts = series.map(lambda v: "n/a" if pd.isna(v) else str(int(v))).value_counts().sort_index()
    bars = ax.bar(counts.index, counts.values, width=0.5, color=BLUE)
    _bar_labels(ax, bars)
    ax.set_title(title)
    ax.set_ylabel("patients")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)


@_styled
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
    axes[1, 1].yaxis.grid(True)
    axes[1, 1].set_axisbelow(True)
    fig.suptitle(f"Patients (n = {len(patients)})", color=INK)
    fig.tight_layout()
    return fig


@_styled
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
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    return fig


@_styled
def plot_sequences(image_bgr: np.ndarray, mask: np.ndarray, title: str = ""):
    """The three MRI sequences of one slice, plus FLAIR with the tumor outline."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, (name, channel) in zip(axes, sequences(image_bgr).items()):
        ax.imshow(channel, cmap="gray", vmin=0, vmax=255)
        ax.set_title(name)
        ax.axis("off")
    _show_mri(axes[3], image_bgr, "FLAIR + mask")
    _contours(axes[3], mask)
    _contour_legend(axes[3], with_prediction=False)
    fig.suptitle(title, color=INK)
    return fig


@_styled
def plot_samples(images: list[np.ndarray], masks: list[np.ndarray], titles: list[str], ncols: int = 4):
    """A grid of slices (FLAIR) with their tumor outlines."""
    nrows = int(np.ceil(len(images) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3.1 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, mask, title in zip(axes.flat, images, masks, titles):
        _show_mri(ax, image, title)
        _contours(ax, mask)
    _contour_legend(axes[-1, 0], with_prediction=False)
    fig.tight_layout()
    return fig


@_styled
def plot_prediction(image_bgr, mask, prob, pred, title: str = ""):
    """Ground truth vs predicted outline (`pred`: the post-processed mask) on the slice, and the tumor probability."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    _show_mri(axes[0], image_bgr, "Outlines")
    _contours(axes[0], mask, pred)
    _contour_legend(axes[0])
    im = axes[1].imshow(prob, cmap=SEQUENTIAL, vmin=0, vmax=1)
    axes[1].set_title("Tumor probability")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.suptitle(title, color=INK)
    return fig


@_styled
def plot_gradcam(image_bgr, cam, mask, pred, title: str = ""):
    """Outlines (ground truth vs predicted mask `pred`) next to the Grad-CAM heatmap over the slice."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    _show_mri(axes[0], image_bgr, "Outlines")
    _contours(axes[0], mask, pred)
    _contour_legend(axes[0])
    _show_mri(axes[1], image_bgr, "Grad-CAM")
    im = axes[1].imshow(cam, cmap=_OVERLAY, vmin=0, vmax=1)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="relevance (normalised)")
    fig.suptitle(title, color=INK)
    return fig


@_styled
def plot_cam_grid(image_bgr, mask, pred, cams: dict[str, np.ndarray], title: str = ""):
    """One slice: outlines (ground truth vs predicted mask `pred`), then one Grad-CAM overlay per entry of `cams`."""
    fig, axes = plt.subplots(1, 1 + len(cams), figsize=(3.6 * (1 + len(cams)), 4))
    _show_mri(axes[0], image_bgr, "Outlines")
    _contours(axes[0], mask, pred)
    _contour_legend(axes[0])
    for ax, (name, cam) in zip(axes[1:], cams.items()):
        _show_mri(ax, image_bgr, name)
        im = ax.imshow(cam, cmap=_OVERLAY, vmin=0, vmax=1)
    fig.colorbar(im, ax=list(axes[1:]), fraction=0.03, pad=0.02, label="relevance (normalised)")
    fig.suptitle(title, color=INK)
    return fig


@_styled
def plot_history(history: pd.DataFrame, metric: str = "dice", mode: str = "max"):
    """Loss, Dice and IoU per epoch for train and validation; the best epoch (by val `metric`) is marked."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    values = history[f"val_{metric}"]
    best = history.loc[values.idxmax() if mode == "max" else values.idxmin(), "epoch"]
    for ax, metric in zip(axes, ("loss", "dice", "iou")):
        ax.plot(history["epoch"], history[f"train_{metric}"], color=BLUE, label="train")
        ax.plot(history["epoch"], history[f"val_{metric}"], color=ORANGE, label="val")
        ax.axvline(best, color=AXIS, linewidth=1)
        ax.set_title(metric.capitalize() if metric != "iou" else "IoU")
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    axes[0].legend(loc="center right")  # the top of the panel holds the best-epoch label
    axes[0].annotate(f"best epoch {best}", xy=(best, 1), xycoords=("data", "axes fraction"),
                     xytext=(4, -4), textcoords="offset points", va="top", fontsize=8, color=INK_MUTED)
    fig.tight_layout()
    return fig
