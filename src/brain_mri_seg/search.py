"""Optuna hyper-parameter search: turns trial suggestions into configs and reports the best trial.

The search space is declared in YAML (`search.space`, dotted config key -> how to sample it):

    training.lr:         {type: float, low: 1.0e-5, high: 1.0e-3, log: true}
    training.batch_size: {type: categorical, choices: [8, 16, 32]}
    training.optimizer:  {type: categorical, choices: {Adam: {name: Adam, params: {}}}}   # label -> whole value

Each search runs on one model: the search file is laid over an experiment config (load_search_config).
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import matplotlib.pyplot as plt
import optuna
import yaml
from optuna.trial import TrialState

from .config import (apply_overrides, check_keys, deep_merge, default_config, get_by_path, load_config, resolve_path,
                     set_by_path)


def load_search_config(search_path: str | Path, experiment_path: str | Path, overrides=()) -> dict:
    """Config of a search on one model: the experiment (model, input, training recipe), then the search file
    (short trials, search space), then the command-line overrides.

    Names left null in the search file come from the experiment's run name <exp>, so every model has its own
    study (search.study_name = <exp>), folder (results/optuna/<exp>) and tuned config
    (configs/experiments/<exp>_tuned.yaml).
    """
    experiment = load_config(experiment_path)
    with open(resolve_path(search_path)) as f:
        search_file = yaml.safe_load(f)
    check_keys({k: v for k, v in search_file.items() if k != "search"}, default_config(), source=str(search_path))
    cfg = apply_overrides(deep_merge(experiment, search_file), overrides)
    name, search = experiment["run_name"], cfg["search"]
    search["study_name"] = search["study_name"] or name
    search["best_experiment"] = search["best_experiment"] or f"configs/experiments/{name}_tuned.yaml"
    search["experiment"] = str(experiment_path)
    if cfg["paths"]["results_dir"] is None:
        cfg["paths"]["results_dir"] = f"results/optuna/{name}"
    return cfg


def set_param(cfg: dict, key: str, value) -> None:
    """Set a dotted config key. A key inside an optimizer `params` block may be new (e.g. weight_decay)."""
    if "params" in key.split(".")[:-1]:
        parent = get_by_path(cfg, key.rsplit(".", 1)[0])
        parent[key.rsplit(".", 1)[1]] = value
    else:
        set_by_path(cfg, key, value)


def suggest(trial: optuna.Trial, key: str, spec: dict):
    """One value for `key` from `trial`, as described by its entry of the search space."""
    kind = spec["type"]
    if kind == "float":
        return trial.suggest_float(key, spec["low"], spec["high"], log=spec.get("log", False))
    if kind == "int":
        return trial.suggest_int(key, spec["low"], spec["high"], log=spec.get("log", False))
    if kind == "categorical":
        choices = spec["choices"]
        if isinstance(choices, dict):  # label -> value, so a whole block (e.g. the optimizer) can be a choice
            return copy.deepcopy(choices[trial.suggest_categorical(key, list(choices))])
        return trial.suggest_categorical(key, choices)
    raise ValueError(f"Unknown search type {kind!r} for {key}")


def sample_config(trial: optuna.Trial, base_cfg: dict, space: dict) -> dict:
    """Copy of `base_cfg` with every entry of `space` set to the value `trial` suggests (in the order listed)."""
    cfg = copy.deepcopy(base_cfg)
    cfg.pop("search", None)
    for key, spec in space.items():
        set_param(cfg, key, suggest(trial, key, spec))
    cfg["run_name"] = f"{base_cfg['run_name']}_trial{trial.number:03d}"
    return cfg


def nested(dotted: dict) -> dict:
    """{"a.b": 1, "a.c": 2} -> {"a": {"b": 1, "c": 2}}"""
    out: dict = {}
    for key, value in dotted.items():
        node = out
        *parents, last = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[last] = value
    return out


def best_overrides(best_cfg: dict, space: dict) -> dict:
    """The searched values of the best trial's config (and the gradient clipping they were found with),
    nested like the config file."""
    return nested({key: get_by_path(best_cfg, key) for key in [*space, "training.grad_clip"]})


def write_best_experiment(best_cfg: dict, space: dict, path: str | Path, experiment: str | Path, run_name: str,
                          trial: int, value: float) -> None:
    """An experiment YAML that inherits the searched experiment (so the model, its input and recipe) and sets
    only the tuned values, ready to train for the full length."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    base = Path(os.path.relpath(resolve_path(experiment), path.resolve().parent)).as_posix()
    body = {"base": base, "run_name": run_name, **best_overrides(best_cfg, space), "wandb": {"tags": ["tuned"]}}
    header = f"# Best of the Optuna search (trial {trial}, validation score {value:.4f}); trained here for the full length.\n"
    path.write_text(header + yaml.safe_dump(body, sort_keys=False))


def best_so_far(values: list[float], mode: str = "max") -> list[float]:
    """Running best of the trial values: the highest so far with mode=max, the lowest with min."""
    pick = max if mode == "max" else min
    return [pick(values[: i + 1]) for i in range(len(values))]


def plot_history(study: optuna.Study, path: str | Path, metric: str, mode: str = "max") -> None:
    """Score of every finished trial and the best so far (the highest with mode=max, the lowest with min)."""
    trials = [t for t in study.trials if t.state == TrialState.COMPLETE]
    if not trials:
        return
    values = [t.value for t in trials]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.scatter([t.number for t in trials], values, s=18, label="trial")
    ax.plot([t.number for t in trials], best_so_far(values, mode), color="C1", label="best so far")
    ax.set(xlabel="trial", ylabel=f"val {metric}", title="Optuna search")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
