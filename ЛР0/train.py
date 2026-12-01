"""ЛР0: один запуск = одна конфигурация.

Использование:
    python train.py --config configs/base.yaml [--seed N] [--eval-test] [--series NAME] [--allow-dirty]

Флаг --allow-dirty разрешает запуск при незакоммиченных изменениях (для отладки).
Итоговые запуски выполняются только из чистого дерева (Правила, п. 4.3).
"""
from __future__ import annotations

import argparse
import csv
import os
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import torch

import harness
from harness import (
    DATA_SPLIT,
    RUNS_DIR,
    accuracy,
    dump_json,
    dump_yaml,
    git_commit,
    load_json,
    load_split,
    load_yaml,
    require_clean_tree,
    sha256,
    versions,
)
from model import predict, train_epochs


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="путь к YAML-конфигурации")
    p.add_argument("--seed", type=int, default=None, help="переопределить seed из конфигурации")
    p.add_argument("--eval-test", action="store_true", help="оценить также на test")
    p.add_argument("--series", default=None, help="имя серии для metadata и тега MLflow")
    p.add_argument("--allow-dirty", action="store_true", help="разрешить незакоммиченные изменения")
    return p.parse_args()


def validate(cfg: dict) -> dict:
    lr = float(cfg["train"]["lr"])
    if lr <= 0:
        raise SystemExit(f"Некорректная конфигурация: lr={lr} (скорость обучения должна быть > 0)")
    if int(cfg["train"]["epochs"]) <= 0:
        raise SystemExit("Некорректная конфигурация: epochs должно быть > 0")
    if int(cfg["train"]["batch_size"]) <= 0:
        raise SystemExit("Некорректная конфигурация: batch_size должно быть > 0")
    if int(cfg["model"]["n_layers"]) < 1:
        raise SystemExit("Некорректная конфигурация: n_layers должно быть >= 1")
    if int(cfg["model"]["hidden"]) < 1:
        raise SystemExit("Некорректная конфигурация: hidden должно быть >= 1")
    return cfg


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def log_mlflow(cfg: dict, run_dir: Path, meta: dict, metrics: dict) -> None:
    import mlflow

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("lr0")
    with mlflow.start_run(run_name=meta["run_id"]):
        mlflow.set_tag("experiment", meta["experiment"])
        mlflow.set_tag("series", meta["series"] or "")
        mlflow.set_tag("seed", str(meta["seed"]))
        mlflow.set_tag("commit", meta["commit"])
        mlflow.log_params(flatten(cfg))
        with open(run_dir / "history.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                step = int(row["epoch"])
                for key in ("train_loss", "val_loss", "val_acc", "epoch_time"):
                    mlflow.log_metric(key, float(row[key]), step=step)
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.log_artifacts(str(run_dir))


def run_training(cfg: dict, run_dir: Path, meta: dict) -> dict:
    seed = int(cfg["seed"])
    eval_test = bool(cfg.get("eval_test", False))

    history_path = run_dir / "history.csv"
    with open(history_path, "w", encoding="utf-8") as f:
        f.write("epoch,train_loss,val_loss,val_acc,epoch_time\n")

    state: dict = {}
    train_start = time.perf_counter()
    for epoch, train_loss, val_loss, val_acc, epoch_time in train_epochs(
        cfg, seed=seed, state=state
    ):
        with open(history_path, "a", encoding="utf-8") as f:
            f.write(f"{epoch},{train_loss:.6f},{val_loss:.6f},{val_acc:.6f},{epoch_time:.6f}\n")
    train_time = time.perf_counter() - train_start

    model = state["model"]
    X, y = state["X"], state["y"]
    loaders = state["loaders"]
    split = load_split()
    device = torch.device(cfg["runtime"]["device"])

    preds = {"val": predict(model, loaders["val"], device)}
    if eval_test:
        preds["test"] = predict(model, loaders["test"], device)

    with open(run_dir / "predictions.csv", "w", encoding="utf-8") as f:
        f.write("split,index,y_true,y_pred\n")
        for part in ("val", "test"):
            if part not in preds:
                continue
            for orig_idx, pr in zip(split[part], preds[part]):
                f.write(f"{part},{orig_idx},{int(y[orig_idx])},{int(pr)}\n")

    # Сводные показатели пересчитываются из predictions.csv и history.csv (Правила, п. 4.2)
    val_pred = preds["val"]
    val_true = y[np.asarray(split["val"])]
    val_acc = accuracy(val_true, val_pred)

    with open(history_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    val_loss = float(rows[-1]["val_loss"])

    metrics = {
        "val_acc": float(val_acc),
        "val_loss": val_loss,
        "train_time": train_time,
    }
    if eval_test:
        test_true = y[np.asarray(split["test"])]
        metrics["test_acc"] = float(accuracy(test_true, preds["test"]))

    dump_json(metrics, run_dir / "metrics.json")

    meta["status"] = "completed"
    meta["end_time"] = datetime.now(timezone.utc).isoformat()
    dump_json(meta, run_dir / "metadata.json")
    return metrics


def main() -> None:
    args = parse_args()
    cfg = load_yaml(Path(args.config))
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg["eval_test"] = bool(args.eval_test)
    cfg = validate(cfg)

    commit = git_commit() if args.allow_dirty else require_clean_tree()

    seed = int(cfg["seed"])
    series = args.series
    device = cfg["runtime"]["device"]
    num_threads = int(cfg["runtime"]["num_threads"])
    torch.set_num_threads(num_threads)

    run_id = f"{series or 'run'}-seed{seed}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    meta = {
        "run_id": run_id,
        "experiment": cfg.get("experiment", "lr0"),
        "series": series,
        "config": Path(args.config).name,
        "status": "running",
        "start_time": datetime.now(timezone.utc).isoformat(),
        "end_time": None,
        "commit": commit,
        "seed": seed,
        "device": device,
        "num_threads": num_threads,
        "split_sha256": sha256(DATA_SPLIT),
        "versions": versions(),
    }
    dump_json(meta, run_dir / "metadata.json")
    dump_yaml(cfg, run_dir / "config.yaml")

    try:
        metrics = run_training(cfg, run_dir, meta)
    except Exception:
        meta["status"] = "failed"
        meta["end_time"] = datetime.now(timezone.utc).isoformat()
        dump_json(meta, run_dir / "metadata.json")
        (run_dir / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise

    log_mlflow(cfg, run_dir, meta, metrics)
    print(f"run_id={run_id} val_acc={metrics['val_acc']:.6f} "
          f"val_loss={metrics['val_loss']:.6f} train_time={metrics['train_time']:.3f}s"
          + (f" test_acc={metrics['test_acc']:.6f}" if "test_acc" in metrics else ""))


if __name__ == "__main__":
    main()
