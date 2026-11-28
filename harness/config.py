"""Configuration loading, merging and validation."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS = {
    "experiment": "lr0",
    "split_seed": 0,
    "seed": 0,
    "model": {"n_layers": 1, "hidden": 64, "dropout": 0.0},
    "train": {"lr": 0.001, "weight_decay": 0.0, "batch_size": 64, "epochs": 30},
    "runtime": {"device": "cpu", "num_threads": 1},
}


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a deep copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _coerce(value: str):
    """Coerce a CLI string into bool/int/float/None or leave as string."""
    low = value.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def _set_dotted(cfg: dict, dotted: str, value: str) -> None:
    keys = [k for k in dotted.split(".") if k]
    if not keys:
        raise ValueError(f"empty override key: {dotted!r}")
    node = cfg
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], dict):
            node[key] = {}
        node = node[key]
    node[keys[-1]] = _coerce(value)


def validate(cfg: dict) -> None:
    """Reject invalid configurations before any training starts."""
    m = cfg["model"]
    t = cfg["train"]
    r = cfg["runtime"]

    if not isinstance(cfg["seed"], int):
        raise ValueError(f"seed must be an int, got {cfg['seed']!r}")
    if not isinstance(cfg["split_seed"], int):
        raise ValueError(f"split_seed must be an int, got {cfg['split_seed']!r}")

    if m["n_layers"] < 1:
        raise ValueError(f"model.n_layers must be >= 1, got {m['n_layers']}")
    if m["hidden"] < 1:
        raise ValueError(f"model.hidden must be >= 1, got {m['hidden']}")
    if not (0.0 <= m["dropout"] <= 1.0):
        raise ValueError(f"model.dropout must be in [0, 1], got {m['dropout']}")

    if not (t["lr"] > 0):
        raise ValueError(
            f"train.lr must be positive, got {t['lr']}; "
            "a non-positive learning rate is invalid and is rejected before training."
        )
    if t["weight_decay"] < 0:
        raise ValueError(f"train.weight_decay must be >= 0, got {t['weight_decay']}")
    if t["batch_size"] < 1:
        raise ValueError(f"train.batch_size must be >= 1, got {t['batch_size']}")
    if t["epochs"] < 1:
        raise ValueError(f"train.epochs must be >= 1, got {t['epochs']}")

    if r["device"] not in ("cpu", "cuda"):
        raise ValueError(f"runtime.device must be 'cpu' or 'cuda', got {r['device']!r}")
    if r["num_threads"] < 1:
        raise ValueError(f"runtime.num_threads must be >= 1, got {r['num_threads']}")


def load_config(path=None, seed=None, overrides=None) -> dict:
    """Load a config: defaults <- YAML file <- CLI seed/overrides, then validate."""
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"config file not found: {path}")
        with open(p, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        cfg = deep_merge(cfg, data)

    if seed is not None:
        cfg["seed"] = int(seed)

    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"invalid override {override!r}, expected key=value")
        key, value = override.split("=", 1)
        _set_dotted(cfg, key.strip(), value.strip())

    validate(cfg)
    return cfg
