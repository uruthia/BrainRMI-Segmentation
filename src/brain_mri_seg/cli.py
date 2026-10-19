"""Command-line pieces shared by the scripts in scripts/.

Importing this module selects matplotlib's non-interactive backend: scripts only write figures to files.
"""

from __future__ import annotations

import argparse

import matplotlib

from .config import load_config

matplotlib.use("Agg")


def make_parser(doc: str, config_help: str | None = "experiment YAML file", config_default: str | None = None,
                config_required: bool = False) -> argparse.ArgumentParser:
    """Parser with the script's docstring as help, `--config` (unless config_help is None) and `--set`."""
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    if config_help is not None:
        parser.add_argument("--config", default=config_default, required=config_required, help=config_help)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    return parser


def add_checkpoint(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", help="default: models/<run_name>.pth of --config")


def config_or_checkpoint(parser: argparse.ArgumentParser, args: argparse.Namespace) -> dict | None:
    """The --config file with the overrides, or None when only --checkpoint is given (it carries its config)."""
    if not (args.config or args.checkpoint):
        parser.error("pass --config, --checkpoint or both")
    return load_config(args.config, args.set) if args.config else None


def add_run_comparison(parser: argparse.ArgumentParser) -> None:
    """--baseline, --runs and --split of the scripts that compare evaluated runs."""
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--split", default="test")
