"""House style and the figures of training and evaluation (dataset plots: eda.py).
Every plot function returns a matplotlib Figure; write it with save_figure().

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


def styled(plot_function):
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
    """Write `fig` to `path` (PDF in this project) (parent folders are created). Keep it open with close=False in notebooks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig)
    return path


def flair(image_bgr: np.ndarray) -> np.ndarray:
    """The FLAIR sequence of a slice. Files store pre-contrast, FLAIR, post-contrast; FLAIR is the middle channel."""
    return image_bgr[..., 1]


def show_mri(ax, image_bgr, title=""):
    ax.imshow(flair(image_bgr), cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")


def draw_outlines(ax, mask=None, pred=None):
    if mask is not None and mask.any():
        ax.contour(mask, levels=[0.5], colors=[BLUE], linewidths=1.5)
    if pred is not None and pred.any():
        ax.contour(pred, levels=[0.5], colors=[ORANGE], linewidths=1.5)


def outline_legend(ax, with_prediction=True):
    handles = [Line2D([0], [0], color=BLUE, lw=2, label="ground truth")]
    if with_prediction:
        handles.append(Line2D([0], [0], color=ORANGE, lw=2, label="prediction"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, labelcolor=INK_SECONDARY)


def bar_labels(ax, bars):
    ax.bar_label(bars, padding=2, fontsize=8, color=INK_SECONDARY)


def y_grid(ax):
    """Horizontal grid lines behind the data."""
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)


def _outlines_panel(ax, image_bgr, mask, pred):
    """FLAIR with the ground-truth and predicted outlines, and their legend."""
    show_mri(ax, image_bgr, "Outlines")
    draw_outlines(ax, mask, pred)
    outline_legend(ax)


@styled
def plot_prediction(image_bgr, mask, prob, pred, title: str = "", show_mask: bool = False):
    """Ground truth vs predicted outline (`pred`: the post-processed mask) on the slice, and the tumor probability.

    show_mask=True adds the ground-truth mask on its own as a first panel.
    """
    fig, axes = plt.subplots(1, 3 if show_mask else 2, figsize=(12 if show_mask else 8, 4.2))
    if show_mask:
        axes[0].imshow(mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[0].set_title("Ground truth")
        axes[0].axis("off")
        axes = axes[1:]
    _outlines_panel(axes[0], image_bgr, mask, pred)
    im = axes[1].imshow(prob, cmap=SEQUENTIAL, vmin=0, vmax=1)
    axes[1].set_title("Tumor probability")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.suptitle(title, color=INK)
    return fig


@styled
def plot_gradcam(image_bgr, cam, mask, pred, title: str = ""):
    """Outlines (ground truth vs predicted mask `pred`) next to the Grad-CAM heatmap over the slice."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    _outlines_panel(axes[0], image_bgr, mask, pred)
    show_mri(axes[1], image_bgr, "Grad-CAM")
    im = axes[1].imshow(cam, cmap=_OVERLAY, vmin=0, vmax=1)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="relevance (normalised)")
    fig.suptitle(title, color=INK)
    return fig


@styled
def plot_cam_grid(image_bgr, mask, pred, cams: dict[str, np.ndarray], title: str = ""):
    """One slice: outlines (ground truth vs predicted mask `pred`), then one Grad-CAM overlay per entry of `cams`."""
    fig, axes = plt.subplots(1, 1 + len(cams), figsize=(3.6 * (1 + len(cams)), 4))
    _outlines_panel(axes[0], image_bgr, mask, pred)
    if not cams:
        raise ValueError("plot_cam_grid needs at least one heatmap")
    for ax, (name, cam) in zip(axes[1:], cams.items()):
        show_mri(ax, image_bgr, name)
        im = ax.imshow(cam, cmap=_OVERLAY, vmin=0, vmax=1)
    fig.colorbar(im, ax=list(axes[1:]), fraction=0.03, pad=0.02, label="relevance (normalised)")
    fig.suptitle(title, color=INK)
    return fig


@styled
def plot_history(history: pd.DataFrame, metric: str = "dice", mode: str = "max"):
    """Loss, Dice and IoU per epoch for train and validation; the best epoch (by val `metric`) is marked."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    values = history[f"val_{metric}"]
    best = history.loc[values.idxmax() if mode == "max" else values.idxmin(), "epoch"]
    for ax, panel in zip(axes, ("loss", "dice", "iou")):
        ax.plot(history["epoch"], history[f"train_{panel}"], color=BLUE, label="train")
        ax.plot(history["epoch"], history[f"val_{panel}"], color=ORANGE, label="val")
        ax.axvline(best, color=AXIS, linewidth=1)
        ax.set_title(panel.capitalize() if panel != "iou" else "IoU")
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        y_grid(ax)
    axes[0].legend(loc="center right")  # the top of the panel holds the best-epoch label
    axes[0].annotate(f"best epoch {best}", xy=(best, 1), xycoords=("data", "axes fraction"),
                     xytext=(4, -4), textcoords="offset points", va="top", fontsize=8, color=INK_MUTED)
    fig.tight_layout()
    return fig


@styled
def plot_cd_diagram(ranks: pd.Series, cd: float, cliques: list[list[str]], title: str = ""):
    """Critical-difference diagram (Demšar 2006): the average rank of every run on an axis (1 = best, left);
    a bar joins runs that are not significantly different (ranks within the critical difference `cd`)."""
    ranks = ranks.sort_values()
    k = len(ranks)
    half = (k + 1) // 2
    # left labels: best runs, the one nearest the centre lowest; right labels: the rest, mirrored
    sides = [(ranks.iloc[:half], 0.4, "right"), (ranks.iloc[half:][::-1], k + 0.6, "left")]
    clique_y = [-0.25 - 0.15 * i for i in range(len(cliques))]
    label_top = (clique_y[-1] if cliques else -0.1) - 0.3
    rows = max(len(side) for side, _, _ in sides)
    fig, ax = plt.subplots(figsize=(7.5, 1.6 + 0.35 * (rows + len(cliques))))
    ax.axis("off")

    ax.plot([1, k], [0, 0], color=INK_SECONDARY, linewidth=1)
    for tick in np.arange(1, k + 0.5, 0.5):
        major = float(tick).is_integer()
        ax.plot([tick, tick], [0, 0.1 if major else 0.05], color=INK_SECONDARY, linewidth=1)
        if major:
            ax.text(tick, 0.16, f"{tick:.0f}", ha="center", va="bottom", fontsize=8, color=INK_SECONDARY)
    ax.text((1 + k) / 2, 0.42, "average rank (1 = best)", ha="center", va="bottom", fontsize=8, color=INK_MUTED)

    ax.plot([1, 1 + cd], [0.85, 0.85], color=ORANGE, linewidth=2)
    for end in (1, 1 + cd):
        ax.plot([end, end], [0.8, 0.9], color=ORANGE, linewidth=1.5)
    ax.text(1 + cd / 2, 0.93, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8, color=ORANGE)

    for group, y in zip(cliques, clique_y):
        ax.plot([ranks[group[0]] - 0.03, ranks[group[-1]] + 0.03], [y, y], color=BLUE, linewidth=4)

    for side, x_label, align in sides:
        for row, (run, rank) in enumerate(side.items()):
            y = label_top - 0.3 * row
            ax.plot([rank, rank, x_label], [0, y, y], color=INK_MUTED, linewidth=1, solid_capstyle="butt")
            pad = -0.05 if align == "right" else 0.05
            ax.text(x_label + pad, y, f"{run} ({rank:.2f})", ha=align, va="center", fontsize=8, color=INK)

    ax.set_xlim(0.4, k + 0.6)
    ax.set_ylim(label_top - 0.3 * rows, 1.15)
    if title:
        ax.set_title(title, pad=4)
    return fig
