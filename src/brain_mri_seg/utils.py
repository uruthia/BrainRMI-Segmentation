"""Seeding, device selection and Weights & Biases setup."""

from __future__ import annotations

import netrc
import os
import random
import warnings

import numpy as np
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


def _has_wandb_key() -> bool:
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:  # `wandb login` stores the key in ~/.netrc
        return netrc.netrc().authenticators("api.wandb.ai") is not None
    except (FileNotFoundError, netrc.NetrcParseError):
        return False


def init_wandb(cfg: dict, job_type: str = "train"):
    """Start a W&B run for `cfg`. The API key is read from the untracked .env file.

    Use it as a context manager (`with init_wandb(cfg) as run:`) so the run is closed
    even if training fails. With wandb.mode=disabled it returns a run that does nothing.
    """
    load_dotenv(project_root() / ".env")  # never overrides variables that are already set
    if os.environ.get("WANDB_API_KEY") == "":
        del os.environ["WANDB_API_KEY"]  # empty placeholder from .env.example
    settings = cfg["wandb"]
    mode = settings["mode"]
    if mode == "online" and not _has_wandb_key():
        warnings.warn(
            "No W&B API key found (fill in WANDB_API_KEY in .env or run `wandb login`). "
            "Logging offline instead; upload later with `wandb sync wandb/offline-run-*`."
        )
        mode = "offline"
    return wandb.init(
        entity=settings["entity"],
        project=settings["project"],
        group=settings["group"],
        tags=settings["tags"],
        name=cfg["run_name"],
        job_type=job_type,
        mode=mode,
        config=cfg,
        dir=project_root(),
    )
