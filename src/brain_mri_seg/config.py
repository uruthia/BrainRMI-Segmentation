"""YAML configs with `base:` inheritance, key checks against configs/default.yaml, and command-line overrides."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

_SCIENTIFIC = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+")
DEFAULT_CONFIG = "configs/default.yaml"
_FREE_KEYS = ("training.optimizer.params",)  # keyword arguments of the optimizer: any name is valid


def project_root() -> Path:
    """The repository root (the folder that holds pyproject.toml)."""
    source_root = Path(__file__).resolve().parents[2]  # src/brain_mri_seg/config.py -> repo
    if (source_root / "pyproject.toml").is_file():
        return source_root
    for folder in (Path.cwd(), *Path.cwd().parents):
        if (folder / "pyproject.toml").is_file():
            return folder
    raise FileNotFoundError("Could not find the repository root (a folder with pyproject.toml).")


def resolve_path(path: str | Path) -> Path:
    """Absolute paths are kept; relative paths are taken from the repository root."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else project_root() / path


def display_path(path: str | Path) -> str:
    """`path` relative to the repository root when it is inside it (for reports that others read)."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(project_root()))
    except ValueError:
        return str(path)


def deep_merge(base: dict, override: dict) -> dict:
    """Copy of `base` updated with `override`; nested dicts are merged key by key."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_value(text: str) -> Any:
    """Parse a command-line value as YAML ("null", "[1, 2]", "{a: 1}"), accepting 1e-4 as a float."""
    value = yaml.safe_load(text)
    if isinstance(value, str) and _SCIENTIFIC.fullmatch(value):
        return float(value)
    return value


def get_by_path(cfg: dict, dotted_key: str) -> Any:
    node = cfg
    for key in dotted_key.split("."):
        if not isinstance(node, dict) or key not in node:
            raise KeyError(f"Unknown config key '{dotted_key}'")
        node = node[key]
    return node


def set_by_path(cfg: dict, dotted_key: str, value: Any) -> None:
    """cfg["a"]["b"] = value for "a.b". The key must already exist, which catches typos."""
    *parents, last = dotted_key.split(".")
    node = get_by_path(cfg, ".".join(parents)) if parents else cfg
    if not isinstance(node, dict) or last not in node:
        raise KeyError(f"Unknown config key '{dotted_key}'")
    node[last] = copy.deepcopy(value)


def apply_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    """Apply "a.b=value" strings to `cfg` in place and return it."""
    for item in overrides:
        key, sep, text = item.partition("=")
        if not sep:
            raise ValueError(f"Override '{item}' must look like key=value")
        set_by_path(cfg, key.strip(), parse_value(text))
    if cfg.get("run_name") is None:
        cfg["run_name"] = f"{cfg['model']['arch']}_{cfg['model']['encoder']}".lower().replace("-", "_")
    return cfg


def check_keys(cfg: dict, reference: dict, where: str = "", source: str = "config") -> None:
    """Raise KeyError for a key of `cfg` that `reference` (the defaults) does not have, so a typo in a
    YAML file fails instead of being ignored. A key whose default is not a dict may hold any value."""
    for key, value in cfg.items():
        dotted = f"{where}{key}"
        if key not in reference:
            raise KeyError(f"Unknown config key '{dotted}' in {source}")
        if isinstance(value, dict) and isinstance(reference[key], dict) and dotted not in _FREE_KEYS:
            check_keys(value, reference[key], f"{dotted}.", source)


def _read_with_bases(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    if path in seen:
        raise ValueError(f"Circular `base:` chain: {' -> '.join(str(p) for p in (*seen, path))}")
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base is None:
        return cfg
    return deep_merge(_read_with_bases((path.parent / base).resolve(), (*seen, path)), cfg)


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict:
    """Read a YAML config (following its `base:` chain), check its keys against configs/default.yaml
    and apply command-line overrides."""
    path = Path(path)
    if not path.is_file():
        path = resolve_path(path)
    cfg = _read_with_bases(path.resolve())
    check_keys(cfg, default_config(), source=str(path))
    return apply_overrides(cfg, overrides)


def default_config() -> dict:
    """configs/default.yaml, the reference for every key."""
    with open(resolve_path(DEFAULT_CONFIG)) as f:
        return yaml.safe_load(f)


def save_config(cfg: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
