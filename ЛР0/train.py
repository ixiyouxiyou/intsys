"""LR0: train and evaluate a single configuration.

Usage:
    python train.py --config configs/base.yaml [--seed N] [--eval-test] [--series NAME]

The final configuration (defaults <- YAML <- CLI) is saved to the run
directory, the run is recorded in MLflow, and metrics are recomputed from
the saved ``history.csv`` / ``predictions.csv``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow

from harness.config import load_config
from harness.gitutil import require_clean_tree
from harness.run import Run
from harness.trainer import train_and_evaluate


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="LR0: train one config")
    p.add_argument("--config", type=str, default=None, help="path to YAML config file")
    p.add_argument("--seed", type=int, default=None, help="override the seed")
    p.add_argument(
        "--eval-test",
        action="store_true",
        help="also evaluate on the held-out test split",
    )
    p.add_argument("--series", type=str, default="run", help="series name (run_id prefix)")
    p.add_argument(
        "--override",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="override a config value (dotted key), repeatable",
    )
    p.add_argument(
        "--allow-dirty",
        action="store_true",
        help="skip the clean-git-tree guard (debug runs only)",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    require_clean_tree(args.allow_dirty)
    cfg = load_config(args.config, seed=args.seed, overrides=args.override)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("lr0")

    run = Run(args.series, cfg, eval_test=args.eval_test)
    with mlflow.start_run(run_name=run.run_id):
        try:
            metrics = train_and_evaluate(run)
        except Exception as exc:  # noqa: BLE001 — record then re-raise
            tb = traceback.format_exc()
            run.finish("failed", error=f"{type(exc).__name__}: {exc}\n{tb}")
            run.log_mlflow()
            print(tb, file=sys.stderr)
            raise
        run.log_mlflow()

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


if __name__ == "__main__":
    main()
