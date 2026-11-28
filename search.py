"""LR0: hyperparameter search with Optuna.

Creates (or resumes) the study ``lr0_search`` in ``sqlite:///optuna.db`` with
TPESampler(seed=42) and MedianPruner(n_startup_trials=5, n_warmup_steps=5).
Each trial is a nested MLflow run and calls the same training function as a
regular ``train.py`` run. Run is sequential (n_jobs=1) for repeatability.

    python search.py [--n-trials 40]
"""
from __future__ import annotations

import argparse
import math
import os
import traceback
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import optuna
import yaml
from optuna.study import MaxTrialsCallback

from harness.gitutil import require_clean_tree
from harness.run import Run
from harness.trainer import train_and_evaluate

# Fallback search space (same format as configs/search_space.yaml), used only if
# that file is missing.
SEARCH_SPACE = {
    "lr": {"type": "float", "low": 1.0e-4, "high": 1.0e-1, "log": True},
    "n_layers": {"type": "int", "low": 1, "high": 3, "log": False},
    "hidden": {"type": "int", "low": 32, "high": 512, "log": True},
    "dropout": {"type": "float", "low": 0.0, "high": 0.5, "log": False},
    "weight_decay": {"type": "float", "low": 1.0e-6, "high": 1.0e-2, "log": True},
    "batch_size": {"type": "categorical", "choices": [32, 64, 128]},
}


def load_space(path: str = "configs/search_space.yaml") -> dict:
    p = Path(path)
    if p.exists():
        with open(p, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    return SEARCH_SPACE


def build_config(trial: optuna.Trial, space: dict = None):
    space = space if space is not None else load_space()
    params = {}
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "float":
            params[name] = trial.suggest_float(
                name, spec["low"], spec["high"], log=spec.get("log", False)
            )
        elif kind == "int":
            params[name] = trial.suggest_int(
                name, spec["low"], spec["high"], log=spec.get("log", False)
            )
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"unknown search-space type {kind!r} for {name!r}")
    cfg = {
        "experiment": "lr0",
        "split_seed": 0,
        "seed": 0,  # fixed training seed for all trials
        "model": {
            "n_layers": params["n_layers"],
            "hidden": params["hidden"],
            "dropout": params["dropout"],
        },
        "train": {
            "lr": params["lr"],
            "weight_decay": params["weight_decay"],
            "batch_size": params["batch_size"],
            "epochs": 30,
        },
        "runtime": {"device": "cpu", "num_threads": 1},
    }
    return params, cfg


def objective(trial: optuna.Trial) -> float:
    params, cfg = build_config(trial)

    with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
        mlflow.log_params(params)
        run = Run("search", cfg, eval_test=False, extra_meta={"trial_number": trial.number})

        def on_epoch(epoch, val_acc):
            mlflow.log_metric("val_acc", val_acc, step=epoch)
            trial.report(val_acc, step=epoch)
            if trial.should_prune():
                mlflow.set_tag("state", "PRUNED")
                raise optuna.TrialPruned()

        try:
            metrics = train_and_evaluate(run, on_epoch=on_epoch)
        except optuna.TrialPruned:
            run.finish("pruned", error="pruned by MedianPruner")
            run.log_mlflow()
            mlflow.set_tag("state", "PRUNED")
            raise
        except Exception as exc:  # noqa: BLE001 — record then abort the study
            tb = traceback.format_exc()
            run.finish("failed", error=f"{type(exc).__name__}: {exc}\n{tb}")
            run.log_mlflow()
            mlflow.set_tag("state", "FAIL")
            raise

        run.log_mlflow()
        val_acc = metrics["val_acc"]
        if math.isnan(val_acc):
            mlflow.set_tag("state", "FAIL")
            return float("nan")
        mlflow.set_tag("state", "COMPLETE")
        return val_acc


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="LR0: Optuna hyperparameter search")
    p.add_argument("--n-trials", type=int, default=40)
    p.add_argument("--study-name", type=str, default="lr0_search")
    p.add_argument(
        "--allow-dirty",
        action="store_true",
        help="skip the clean-git-tree guard (debug runs only)",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    require_clean_tree(args.allow_dirty)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("lr0")

    study = optuna.create_study(
        study_name=args.study_name,
        storage="sqlite:///optuna.db",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    )

    with mlflow.start_run(run_name=args.study_name):
        mlflow.set_tag("experiment", "lr0")
        mlflow.set_tag("kind", "optuna_search")
        study.optimize(
            objective,
            n_trials=args.n_trials,
            callbacks=[MaxTrialsCallback(args.n_trials, states=None)],
        )

    print(study.trials_dataframe().to_string())
    print("Best trial:", study.best_trial.number, "value:", study.best_trial.value)
    print("Best params:", study.best_trial.params)


if __name__ == "__main__":
    main()
