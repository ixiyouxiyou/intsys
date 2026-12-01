"""Общие утилиты каркаса ЛР0: конфигурация, seed, данные, метрики, git, версии."""
from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_SPLIT = PROJECT_ROOT / "data" / "split.json"
RUNS_DIR = PROJECT_ROOT / "runs"


# ---------- файлы ----------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def dump_yaml(obj: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ---------- воспроизводимость ----------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def git_commit() -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def git_dirty() -> str:
    r = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    return r.stdout.strip()


def require_clean_tree() -> str:
    """Возвращает полный хеш коммита, если рабочее дерево чистое, иначе останавливает запуск."""
    dirty = git_dirty()
    if dirty:
        raise SystemExit(
            "Есть незакоммиченные изменения — итоговый запуск невозможен:\n" + dirty
        )
    return git_commit()


# ---------- данные ----------

def load_split() -> dict:
    split = load_json(DATA_SPLIT)
    _validate_split(split)
    return split


def _validate_split(split: dict) -> None:
    parts = [split["train"], split["val"], split["test"]]
    if any(len(p) == 0 for p in parts):
        raise SystemExit("Пустой набор данных в data/split.json")
    all_idx = parts[0] + parts[1] + parts[2]
    if len(all_idx) != 1797:
        raise SystemExit(f"data/split.json содержит {len(all_idx)} индексов, ожидалось 1797")
    if len(set(all_idx)) != len(all_idx):
        raise SystemExit("data/split.json содержит пересекающиеся индексы")


# ---------- метрики ----------

def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


# ---------- окружение ----------

def versions() -> dict:
    import importlib.metadata as md

    def v(pkg: str) -> str:
        try:
            return md.version(pkg)
        except Exception:
            return ""

    return {
        "python": platform.python_version(),
        "torch": v("torch"),
        "scikit-learn": v("scikit-learn"),
        "optuna": v("optuna"),
        "mlflow": v("mlflow"),
    }
