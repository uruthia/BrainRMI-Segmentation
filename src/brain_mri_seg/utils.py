"""Seeding, device selection, provenance and Weights & Biases setup."""

from __future__ import annotations

import netrc
import os
import platform
import random
import subprocess
import warnings

import albumentations
import numpy as np
import segmentation_models_pytorch as smp
import torch
import wandb
from dotenv import load_dotenv

from .config import project_root


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS


def get_device(spec: str = "auto") -> torch.device:
    """"auto" picks the best available device: CUDA, then Apple MPS, then CPU."""
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=project_root(), capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def provenance(device: str | torch.device | None = None) -> dict:
    """What produced a result: git commit (and whether the tree had local changes), versions, device."""
    commit = _git("rev-parse", "HEAD")
    # results/ is excluded: runs write their own outputs there
    status = _git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results")
    return {
        "git_commit": commit,
        "git_dirty": bool(status) if status is not None else None,
        "python": platform.python_version(),
        "torch": str(torch.__version__),  # a TorchVersion object would not load with weights_only=True
        "segmentation_models_pytorch": smp.__version__,
        "albumentations": albumentations.__version__,
        "device": str(device) if device is not None else None,
    }


def _has_wandb_key() -> bool:
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:  # `wandb login` stores the key in ~/.netrc
        return netrc.netrc().authenticators("api.wandb.ai") is not None
    except (FileNotFoundError, netrc.NetrcParseError):
        return False


def wandb_group(cfg: dict) -> str:
    """W&B group of a run: wandb.group, or by default the model family (model.arch: Unet, TransUNet, ...),
    so the final runs and the Optuna trials of one architecture sit together."""
    return cfg["wandb"]["group"] or cfg["model"]["arch"]


def init_wandb(cfg: dict, job_type: str | None = None):
    """Start a W&B run for `cfg` in its group (wandb_group); job_type defaults to wandb.job_type (train, optuna).
    The API key comes from WANDB_API_KEY (also read from an untracked .env file) or `wandb login`.

    Use it as a context manager (`with init_wandb(cfg) as run:`) so the run is closed
    even if training fails. With wandb.mode=disabled it returns a run that does nothing.
    """
    load_dotenv(project_root() / ".env")  # never overrides variables that are already set
    if os.environ.get("WANDB_API_KEY") == "":
        del os.environ["WANDB_API_KEY"]  # an empty `WANDB_API_KEY=` line counts as no key
    settings = cfg["wandb"]
    mode = settings["mode"]
    if mode == "online" and not _has_wandb_key():
        warnings.warn(
            "No W&B API key found (put WANDB_API_KEY=... in .env or run `wandb login`). "
            "Logging offline instead; upload later with `wandb sync wandb/offline-run-*`."
        )
        mode = "offline"
    return wandb.init(
        entity=settings["entity"],
        project=settings["project"],
        group=wandb_group(cfg),
        tags=settings["tags"],
        name=cfg["run_name"],
        job_type=job_type or settings.get("job_type", "train"),
        mode=mode,
        config=cfg,
        dir=project_root(),
    )
