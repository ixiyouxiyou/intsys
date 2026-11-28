"""Data preparation and loading for LR0 (scikit-learn ``load_digits``)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data")
SPLIT_PATH = DATA_DIR / "split.json"
MANIFEST_PATH = DATA_DIR / "manifest.json"

N_CLASSES = 10
FEATURE_SCALE = 16.0  # pixels are integers in [0, 16]; divide by 16 -> [0, 1]


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_split(y, train, val, test) -> None:
    parts = {"train": train, "val": val, "test": test}
    total = sum(len(v) for v in parts.values())
    assert total == len(y), f"parts total {total} != {len(y)}"

    seen = set()
    for name, idxs in parts.items():
        assert len(idxs) == len(set(idxs)), f"{name} has duplicate indices"
        seen.update(idxs)
    assert seen == set(range(len(y))), "parts do not partition the dataset exactly"

    for name, idxs in parts.items():
        classes = set(y[np.asarray(idxs, dtype=int)])
        assert classes == set(range(N_CLASSES)), f"{name} is missing classes: {classes}"


def prepare_split() -> dict:
    """Create data/split.json (train/val/test indices) and data/manifest.json."""
    import sklearn

    X, y = load_digits(return_X_y=True)
    idx = np.arange(len(y))

    rest, test = train_test_split(idx, test_size=0.2, stratify=y, random_state=0)
    train, val = train_test_split(rest, test_size=0.25, stratify=y[rest], random_state=0)

    train = sorted(int(i) for i in train)
    val = sorted(int(i) for i in val)
    test = sorted(int(i) for i in test)

    _verify_split(y, train, val, test)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    split = {"train": train, "val": val, "test": test}
    with open(SPLIT_PATH, "w", encoding="utf-8") as fh:
        json.dump(split, fh, indent=2)
        fh.write("\n")

    digest = sha256_of(SPLIT_PATH)
    manifest = {
        "digits": {
            "source": "scikit-learn load_digits (handwritten digits, 8x8, 64 features)",
            "source_version": sklearn.__version__,
            "split_rule": (
                "split_seed=0. First split off test (20%, stratify=y, random_state=0); "
                "then split the remainder into train and val (val = 25% of the remainder, "
                "stratify=y[rest], random_state=0). Features are divided by 16."
            ),
            "n_total": int(len(y)),
            "n_train": len(train),
            "n_val": len(val),
            "n_test": len(test),
            "n_classes": N_CLASSES,
            "split_file": str(SPLIT_PATH),
            "split_sha256": digest,
        }
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print(
        f"Wrote {SPLIT_PATH}: train={len(train)} val={len(val)} test={len(test)} "
        f"(total={len(y)}), split.json sha256={digest}"
    )
    print(f"Wrote {MANIFEST_PATH}")
    return split


def load_split() -> dict:
    with open(SPLIT_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_arrays():
    """Return (X, y) with X scaled to [0, 1] by dividing by 16."""
    X, y = load_digits(return_X_y=True)
    X = X.astype("float32") / FEATURE_SCALE
    y = y.astype("int64")
    return X, y
