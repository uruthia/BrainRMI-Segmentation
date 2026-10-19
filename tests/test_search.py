import optuna
import pytest
import yaml

from brain_mri_seg.config import load_config, resolve_path
from brain_mri_seg.search import (best_overrides, best_so_far, load_search_config, nested, sample_config, set_param,
                                  write_best_experiment)
from brain_mri_seg.tracking import wandb_group
from brain_mri_seg.training import run_training

with open(resolve_path("configs/optuna_search.yaml")) as f:
    SPACE = yaml.safe_load(f)["search"]["space"]  # the real search space, so a typo in it fails here
PARAMS = {"training.lr": 3e-4, "training.batch_size": 16, "training.optimizer": "SGD_Nesterov",
          "training.optimizer.params.weight_decay": 1e-4, "training.loss.dice_weight": 1.5,
          "data.augment.rotate.limit": 12, "training.scheduler.patience": 2}


def test_sample_config_applies_every_suggestion(cfg):
    trial = optuna.trial.FixedTrial(PARAMS, number=7)
    out = sample_config(trial, cfg, SPACE)
    assert out["training"]["lr"] == 3e-4
    assert out["training"]["optimizer"] == {"name": "SGD", "params": {"momentum": 0.9, "nesterov": True,
                                                                      "weight_decay": 1e-4}}
    assert out["training"]["loss"]["dice_weight"] == 1.5
    assert out["data"]["augment"]["rotate"] == {"limit": 12, "p": 0.5}  # the other keys of the block stay
    assert out["run_name"].endswith("_trial007")
    assert cfg["training"]["lr"] == 1e-4  # the base config is not modified


def test_optimizer_choice_does_not_leak_between_trials(cfg):
    sample_config(optuna.trial.FixedTrial(PARAMS), cfg, SPACE)
    assert cfg["training"]["optimizer"] == {"name": "Adam", "params": {}}


def test_unknown_key_is_rejected(cfg):
    with pytest.raises(KeyError):
        set_param(cfg, "training.learning_rate", 1e-3)
    set_param(cfg, "training.optimizer.params.weight_decay", 1e-3)  # new keys are fine inside `params`


def test_best_overrides_are_nested_and_keep_grad_clip(cfg):
    best = sample_config(optuna.trial.FixedTrial(PARAMS), cfg, SPACE)
    best["training"]["grad_clip"] = 1.0
    out = best_overrides(best, SPACE)
    assert out["training"]["lr"] == 3e-4 and out["training"]["grad_clip"] == 1.0
    assert out["data"] == {"augment": {"rotate": {"limit": 12}}}
    assert nested({"a.b": 1, "a.c": 2}) == {"a": {"b": 1, "c": 2}}


def test_space_matches_the_params():
    assert set(SPACE) == set(PARAMS)


def test_best_so_far_follows_the_monitor_mode():
    assert best_so_far([0.5, 0.7, 0.6]) == [0.5, 0.7, 0.7]
    assert best_so_far([0.5, 0.7, 0.4], mode="min") == [0.5, 0.5, 0.4]


def test_on_epoch_exception_stops_training(data_cfg):
    data_cfg["training"]["epochs"] = 3
    data_cfg["training"]["save_checkpoint"] = False
    data_cfg["calibration"]["enabled"] = False
    seen = []

    def on_epoch(epoch, val_metrics):
        seen.append((epoch, val_metrics["dice"]))
        if epoch == 2:
            raise optuna.TrialPruned()

    with pytest.raises(optuna.TrialPruned):
        run_training(data_cfg, on_epoch=on_epoch)
    assert [e for e, _ in seen] == [1, 2]


def test_search_config_keeps_the_model_of_the_experiment():
    cfg = load_search_config("configs/optuna_search.yaml", "configs/experiments/transunet_r50_vit_b16.yaml",
                             ["training.epochs=2"])
    assert cfg["model"]["arch"] == "TransUNet" and cfg["run_name"] == "transunet_r50_vit_b16"
    assert cfg["training"]["optimizer"]["name"] == "AdamW"  # the experiment's recipe ...
    assert cfg["training"]["epochs"] == 2 and cfg["training"]["save_checkpoint"] is False  # ... under the search file
    assert cfg["search"]["study_name"] == "transunet_r50_vit_b16"
    assert cfg["paths"]["results_dir"] == "results/optuna/transunet_r50_vit_b16"
    assert cfg["search"]["best_experiment"] == "configs/experiments/transunet_r50_vit_b16_tuned.yaml"


def test_tuned_experiment_inherits_the_searched_model(tmp_path):
    experiment = "configs/experiments/unetr_vit_b16.yaml"
    cfg = load_search_config("configs/optuna_search.yaml", experiment)
    best = sample_config(optuna.trial.FixedTrial(PARAMS), cfg, SPACE)
    path = tmp_path / "unetr_vit_b16_tuned.yaml"
    write_best_experiment(best, SPACE, path, experiment, run_name="unetr_vit_b16_tuned", trial=3, value=0.8)
    tuned = load_config(path)
    assert tuned["model"] == load_config(experiment)["model"]
    assert tuned["run_name"] == "unetr_vit_b16_tuned" and tuned["training"]["lr"] == 3e-4
    assert tuned["training"]["epochs"] == 50 and tuned["training"]["warmup_epochs"] == 3  # not the short trials


def test_wandb_groups_follow_the_model_family(cfg):
    assert wandb_group(cfg) == "Unet" and cfg["wandb"]["job_type"] == "train"
    trials = load_search_config("configs/optuna_search.yaml", "configs/experiments/transunet_r50_vit_b16.yaml")
    assert wandb_group(trials) == "TransUNet"  # same group as the final TransUNet run
    assert trials["wandb"]["job_type"] == "optuna" and trials["wandb"]["tags"] == ["optuna"]
    final = load_config("configs/experiments/unet_resnet34.yaml")
    assert wandb_group(final) == "Unet" and final["wandb"]["tags"] == ["final"]
    cfg["wandb"]["group"] = "ablation"
    assert wandb_group(cfg) == "ablation"


def test_typo_in_the_search_file_is_rejected(tmp_path):
    bad = tmp_path / "search.yaml"
    bad.write_text("traning: {epochs: 2}\nsearch: {}\n")
    with pytest.raises(KeyError, match="traning"):
        load_search_config(bad, "configs/experiments/unet_resnet34.yaml")
