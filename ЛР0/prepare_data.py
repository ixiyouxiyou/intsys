"""ЛР0 3.1: подготовка разбиения данных и манифеста.

    python prepare_data.py

Создаёт data/split.json (индексы train/val/test) и data/manifest.json
(источник, версия, правило разбиения, размеры, SHA-256).
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    DATA.mkdir(exist_ok=True)

    X, y = load_digits(return_X_y=True)
    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=0.2, stratify=y, random_state=0)
    train, val = train_test_split(rest, test_size=0.25, stratify=y[rest], random_state=0)

    train = np.asarray(train)
    val = np.asarray(val)
    test = np.asarray(test)

    # Проверки (ЛР0 3.1, п. 4): не пересекаются, в сумме 1797, все 10 классов в каждой части
    assert len(train) == 1077, len(train)
    assert len(val) == 360, len(val)
    assert len(test) == 360, len(test)
    all_idx = np.concatenate([train, val, test])
    assert len(all_idx) == 1797
    assert len(np.unique(all_idx)) == 1797, "индексы пересекаются"
    for name, part in (("train", train), ("val", val), ("test", test)):
        assert len(np.unique(y[part])) == 10, f"в части {name} не все 10 классов"

    split = {"train": train.tolist(), "val": val.tolist(), "test": test.tolist()}
    split_path = DATA / "split.json"
    split_path.write_text(json.dumps(split, indent=2), encoding="utf-8")
    h = sha256(split_path)

    manifest = {
        "digits": {
            "source": "scikit-learn sklearn.datasets.load_digits (встроенный набор, скачивание не требуется)",
            "version": md.version("scikit-learn"),
            "n_records": 1797,
            "description": "рукописные цифры 8x8 (64 признака, значения 0..16); признаки делятся на 16 при загрузке",
            "split_rule": "stratified: test 20%, затем val 25% от остатка; random_state=0 (split_seed)",
            "sizes": {"train": int(len(train)), "val": int(len(val)), "test": int(len(test))},
            "checks": "части не пересекаются, в сумме 1797, в каждой есть все 10 классов",
            "sha256_split_json": h,
        }
    }
    (DATA / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"train={len(train)} val={len(val)} test={len(test)}")
    print(f"sha256(split.json)={h}")


if __name__ == "__main__":
    main()
