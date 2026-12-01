"""ЛР0: поиск гиперпараметров в Optuna (40 trial, последовательно).

Использование:
    python search.py [--n-trials N]

Чтобы показать продолжение после обрыва: сначала `--n-trials 12`, затем `--n-trials 40`.
Нумерация trial продолжается, общее число доходит до 40 (load_if_exists=True).
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import optuna
from optuna.study import MaxTrialsCallback

from harness import load_yaml
from model import train_epochs

SEARCH_SPACE_PATH = Path(__file__).resolve().parent / "configs" / "search_space.yaml"
FIXED_EPOCHS = 30
FIXED_SEED = 0


def suggest(trial: optuna.Trial, name: str, spec: dict):
    t = spec["type"]
    if t == "float":
        return trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
    if t == "int":
        return trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
    if t == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    raise ValueError(f"Неизвестный тип параметра {t}")


def build_params(trial: optuna.Trial, space: dict) -> dict:
    return {name: suggest(trial, name, spec) for name, spec in space.items()}


def objective(trial: optuna.Trial, space: dict) -> float:
    hp = build_params(trial, space)
    params = {
        "experiment": "lr0",
        "split_seed": 0,
        "seed": FIXED_SEED,
        "model": {
            "n_layers": int(hp["n_layers"]),
            "hidden": int(hp["hidden"]),
            "dropout": float(hp["dropout"]),
        },
        "train": {
            "lr": float(hp["lr"]),
            "weight_decay": float(hp["weight_decay"]),
            "batch_size": int(hp["batch_size"]),
            "epochs": FIXED_EPOCHS,
        },
        "runtime": {"device": "cpu", "num_threads": 1},
    }
    with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
        mlflow.log_params(hp)
        val_acc = float("nan")
        for epoch, _train_loss, _val_loss, val_acc, _epoch_time in train_epochs(
            params, seed=FIXED_SEED, epochs=FIXED_EPOCHS
        ):
            mlflow.log_metric("val_acc", val_acc, step=epoch)
            trial.report(val_acc, step=epoch)
            if trial.should_prune():
                mlflow.set_tag("state", "PRUNED")
                raise optuna.TrialPruned()
        mlflow.set_tag("state", "FAIL" if math.isnan(val_acc) else "COMPLETE")
        return val_acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=40, help="число trial в этом запуске")
    args = ap.parse_args()

    space = load_yaml(SEARCH_SPACE_PATH)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("lr0")

    study = optuna.create_study(
        study_name="lr0_search",
        storage="sqlite:///optuna.db",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    )
    with mlflow.start_run(run_name="lr0_search"):
        study.optimize(
            lambda trial: objective(trial, space),
            n_trials=args.n_trials,
            callbacks=[MaxTrialsCallback(40, states=None)],
        )

    best = study.best_trial
    print("best_trial", best.number, "val_acc", best.value)
    print("best_params", best.params)


if __name__ == "__main__":
    main()
