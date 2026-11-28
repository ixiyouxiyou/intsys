"""Write the best trial's parameters to configs/best.yaml.

    python save_best.py            # -> configs/best.yaml (from lr0_search)
    python save_best.py --out configs/best.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import optuna
import yaml


def main(argv=None):
    p = argparse.ArgumentParser(description="Save best Optuna trial to a config file")
    p.add_argument("--study-name", type=str, default="lr0_search")
    p.add_argument("--storage", type=str, default="sqlite:///optuna.db")
    p.add_argument("--out", type=str, default="configs/best.yaml")
    args = p.parse_args(argv)

    study = optuna.load_study(study_name=args.study_name, storage=args.storage)
    trial = study.best_trial
    params = trial.params

    cfg = {
        "experiment": "lr0",
        "split_seed": 0,
        "seed": 0,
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

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"Best trial #{trial.number}, val_acc={trial.value:.6f}")
    print(f"params={params}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
