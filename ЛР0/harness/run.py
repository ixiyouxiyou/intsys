"""Run directory, metadata, metrics and MLflow logging.

Each run lives in ``runs/<run_id>/`` and contains:

* ``config.yaml``      — final configuration (defaults + file + CLI overrides)
* ``metadata.json``    — run_id, series, status, times, commit, versions, seed, hash
* ``history.csv``      — per-epoch train_loss / val_loss / val_acc / epoch time
* ``predictions.csv``  — per-image predictions (split, index, y_true, y_pred)
* ``metrics.json``     — summary metrics recomputed from history.csv / predictions.csv

Status is ``running`` -> ``completed`` / ``failed`` (or ``pruned`` for Optuna trials).
"""
from __future__ import annotations

import csv
import json
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import torch
import yaml

from . import data as data_mod
from .gitutil import git_commit

RUNS_DIR = Path("runs")

HISTORY_COLUMNS = ["epoch", "train_loss", "val_loss", "val_acc", "epoch_time_seconds"]
PREDICTIONS_COLUMNS = ["split", "index", "y_true", "y_pred"]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_run_id(series: str, seed: int) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{series}-s{seed}-{stamp}-{uuid.uuid4().hex[:6]}"


def versions() -> dict:
    import numpy
    import pandas
    import sklearn

    v = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit-learn": sklearn.__version__,
        "mlflow": mlflow.__version__,
    }
    try:
        import optuna

        v["optuna"] = optuna.__version__
    except ImportError:
        v["optuna"] = None
    return v


def flatten(cfg: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in cfg.items():
        k = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(flatten(value, k))
        else:
            out[k] = value
    return out


class Run:
    def __init__(self, series: str, config: dict, eval_test: bool = False, extra_meta: dict = None):
        self.series = series
        self.config = config
        self.eval_test = eval_test
        self.extra_meta = extra_meta or {}
        self.run_id = make_run_id(series, config["seed"])
        self.dir = RUNS_DIR / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)

        self.commit = git_commit()
        self.split_sha256 = data_mod.sha256_of(data_mod.SPLIT_PATH)
        self.status = "running"
        self.start_time = now_iso()
        self.end_time = None
        self.error = None
        self.metrics = None

        self._history_file = self.dir / "history.csv"
        self._predictions_file = self.dir / "predictions.csv"

        self._write_config()
        self._write_metadata()

    # -- file writing -----------------------------------------------------
    def _write_config(self) -> None:
        text = yaml.safe_dump(
            self.config, sort_keys=False, default_flow_style=False, allow_unicode=True
        )
        (self.dir / "config.yaml").write_text(text, encoding="utf-8")

    def _metadata(self) -> dict:
        meta = {
            "run_id": self.run_id,
            "series": self.series,
            "status": self.status,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "commit": self.commit,
            "seed": self.config["seed"],
            "split_seed": self.config["split_seed"],
            "split_sha256": self.split_sha256,
            "device": self.config["runtime"]["device"],
            "num_threads": self.config["runtime"]["num_threads"],
            "eval_test": self.eval_test,
            "versions": versions(),
        }
        if self.error is not None:
            meta["error"] = self.error
        meta.update(self.extra_meta)
        return meta

    def _write_metadata(self) -> None:
        (self.dir / "metadata.json").write_text(
            json.dumps(self._metadata(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def log_epoch(self, epoch, train_loss, val_loss, val_acc, epoch_time) -> None:
        row = {
            "epoch": int(epoch),
            "train_loss": round(float(train_loss), 8),
            "val_loss": round(float(val_loss), 8),
            "val_acc": round(float(val_acc), 8),
            "epoch_time_seconds": round(float(epoch_time), 8),
        }
        self._append_csv(self._history_file, HISTORY_COLUMNS, [row])

    def log_predictions(self, split, indices, y_true, y_pred) -> None:
        rows = [
            {
                "split": split,
                "index": int(idx),
                "y_true": int(t),
                "y_pred": int(p),
            }
            for idx, t, p in zip(indices, y_true, y_pred)
        ]
        self._append_csv(self._predictions_file, PREDICTIONS_COLUMNS, rows)

    @staticmethod
    def _append_csv(path, columns, rows) -> None:
        new = not path.exists()
        with open(path, "a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            if new:
                writer.writeheader()
            for row in rows:
                writer.writerow(row)

    # -- lifecycle --------------------------------------------------------
    def finish(self, status: str = "completed", error: str = None) -> dict:
        self.status = status
        self.error = error
        self.end_time = now_iso()
        if status == "completed":
            self.metrics = self._compute_and_write_metrics()
        self._write_metadata()
        return self.metrics

    # -- metrics (recomputed from the result files, not from memory) ------
    def _read_history(self):
        with open(self._history_file, encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def _read_predictions(self):
        with open(self._predictions_file, encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    @staticmethod
    def _acc(rows):
        if not rows:
            return None
        return sum(1 for r in rows if r["y_true"] == r["y_pred"]) / len(rows)

    def _compute_and_write_metrics(self) -> dict:
        hist = self._read_history()
        preds = self._read_predictions()

        val_rows = [r for r in preds if r["split"] == "val"]
        metrics = {
            "run_id": self.run_id,
            "val_acc": round(self._acc(val_rows), 6),
            "val_loss": round(float(hist[-1]["val_loss"]), 6),
            "epochs": len(hist),
            "train_time_seconds": round(
                sum(float(h["epoch_time_seconds"]) for h in hist), 6
            ),
        }
        test_rows = [r for r in preds if r["split"] == "test"]
        if test_rows:
            metrics["test_acc"] = round(self._acc(test_rows), 6)

        (self.dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return metrics

    # -- MLflow -----------------------------------------------------------
    def log_mlflow(self, extra_tags: dict = None) -> None:
        tags = {
            "experiment": "lr0",
            "series": self.series,
            "seed": str(self.config["seed"]),
            "commit": self.commit,
            "status": self.status,
        }
        if extra_tags:
            tags.update(extra_tags)
        mlflow.set_tags(tags)
        mlflow.log_params(flatten(self.config))

        for h in self._read_history():
            mlflow.log_metric("train_loss", float(h["train_loss"]), step=int(h["epoch"]))
            mlflow.log_metric("val_loss", float(h["val_loss"]), step=int(h["epoch"]))
            mlflow.log_metric("val_acc", float(h["val_acc"]), step=int(h["epoch"]))

        if self.status == "completed":
            m = self.metrics or json.loads(
                (self.dir / "metrics.json").read_text(encoding="utf-8")
            )
            for key in ("val_acc", "val_loss", "test_acc", "train_time_seconds"):
                if key in m and m[key] is not None:
                    mlflow.log_metric(key, float(m[key]))

        mlflow.log_artifacts(str(self.dir))
