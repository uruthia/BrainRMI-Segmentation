"""Hyper-parameter search with Optuna (TPE sampler, median pruner); the objective is the best validation Dice.

    python scripts/optuna_search.py --config configs/optuna_search.yaml --n-trials 2 --set data.limit=64 training.epochs=2
    python scripts/optuna_search.py --config configs/optuna_search.yaml                     # U-Net ResNet34
    python scripts/optuna_search.py --config configs/optuna_search.yaml --experiment configs/experiments/unetr_vit_b16.yaml

The search file is laid over the experiment, which fixes the model, its input and its training recipe; every
model gets its own study, folder (results/optuna/<run_name>) and tuned config (experiments/<run_name>_tuned.yaml).
The study is stored in <results_dir>/study.db, so an interrupted search resumes and a second call only runs the
missing trials. Writes trials.csv, history.png and the best values as an experiment config (search.best_experiment).
"""

import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import optuna  # noqa: E402
from optuna.trial import FixedTrial, TrialState  # noqa: E402

from brain_mri_seg.config import display_path, resolve_path  # noqa: E402
from brain_mri_seg.engine import run_training  # noqa: E402
from brain_mri_seg.search import load_search_config, sample_config, write_best_experiment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="search YAML file")
    parser.add_argument("--experiment", default="configs/experiments/unet_resnet34.yaml",
                        help="experiment YAML of the model to tune (default: %(default)s)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    parser.add_argument("--n-trials", type=int, help="total number of trials of the study (default: search.n_trials)")
    args = parser.parse_args()

    cfg = load_search_config(args.config, args.experiment, args.set)
    search = cfg["search"]
    space, metric = search["space"], cfg["training"]["monitor"]["metric"]
    out_dir = resolve_path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    study = optuna.create_study(
        study_name=search["study_name"],
        storage=f"sqlite:///{out_dir / 'study.db'}",
        load_if_exists=True,
        direction="maximize" if cfg["training"]["monitor"]["mode"] == "max" else "minimize",
        sampler=optuna.samplers.TPESampler(seed=search["seed"]),
        pruner=optuna.pruners.MedianPruner(**search["pruner"]),
    )

    def objective(trial: optuna.Trial) -> float:
        trial_cfg = sample_config(trial, cfg, space)
        print(f"\ntrial {trial.number}: {trial.params}")

        def on_epoch(epoch: int, val_metrics: dict) -> None:
            trial.report(val_metrics[metric], epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return run_training(trial_cfg, on_epoch=on_epoch)[f"val_{metric}"]

    done = len(study.get_trials(states=(TrialState.COMPLETE, TrialState.PRUNED)))
    todo = (args.n_trials or search["n_trials"]) - done
    print(f"{done} trials already finished, {max(todo, 0)} to run")
    if todo > 0:
        study.optimize(objective, n_trials=todo)

    study.trials_dataframe().to_csv(out_dir / "trials.csv", index=False)
    plot_history(study, out_dir / "history.png", metric)
    best = study.best_trial
    best_cfg = sample_config(FixedTrial(best.params), cfg, space)
    write_best_experiment(best_cfg, space, resolve_path(search["best_experiment"]), search["experiment"],
                          run_name=f"{cfg['run_name']}_tuned", trial=best.number, value=best.value)
    print(f"\nBest trial {best.number}: val {metric} {best.value:.4f}\n{best.params}")
    print(f"Best values -> {display_path(resolve_path(search['best_experiment']))}")
    print(f"Trials -> {display_path(out_dir / 'trials.csv')}")


def plot_history(study: optuna.Study, path, metric: str) -> None:
    """Score of every finished trial and the best so far."""
    trials = [t for t in study.trials if t.state == TrialState.COMPLETE]
    if not trials:
        return
    values = [t.value for t in trials]
    best_so_far = [max(values[: i + 1]) for i in range(len(values))]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.scatter([t.number for t in trials], values, s=18, label="trial")
    ax.plot([t.number for t in trials], best_so_far, color="C1", label="best so far")
    ax.set(xlabel="trial", ylabel=f"best val {metric}", title="Optuna search")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
