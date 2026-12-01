"""Проверки реализации ЛР0 (раздел 3.4). Результаты в отчёт не входят."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import harness
from harness import accuracy, load_split

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def run_train(*extra):
    return subprocess.run(
        [PY, str(ROOT / "train.py"), "--config", str(ROOT / "configs" / "base.yaml"),
         "--allow-dirty", *extra],
        capture_output=True, text=True, cwd=str(ROOT),
    )


def test_accuracy_example():
    # 3.4: предсказания [1,2,3,3] при ответах [1,2,3,4] -> 0.75
    assert accuracy([1, 2, 3, 3], [1, 2, 3, 4]) == pytest.approx(0.75)


def test_split_integrity():
    split = load_split()
    all_idx = split["train"] + split["val"] + split["test"]
    assert len(all_idx) == 1797
    assert len(set(all_idx)) == 1797
    assert len(split["train"]) == 1077
    assert len(split["val"]) == 360
    assert len(split["test"]) == 360


def test_lr_negative_rejected(tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("experiment: lr0\nseed: 0\n"
                   "model: {n_layers: 1, hidden: 64, dropout: 0.0}\n"
                   "train: {lr: -1, weight_decay: 0.0, batch_size: 64, epochs: 30}\n"
                   "runtime: {device: cpu, num_threads: 1}\n", encoding="utf-8")
    r = subprocess.run(
        [PY, str(ROOT / "train.py"), "--config", str(cfg), "--allow-dirty"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert r.returncode != 0
    assert "lr" in r.stdout + r.stderr and "должна быть" in r.stdout + r.stderr


def _history_metrics(path: Path):
    """Колонки, воспроизводимые по seed: все, кроме wall-clock времени эпохи."""
    import csv
    with open(path, encoding="utf-8") as f:
        return [(r["epoch"], r["train_loss"], r["val_loss"], r["val_acc"]) for r in csv.DictReader(f)]


def test_seed_reproducibility():
    r0 = run_train("--seed", "0")
    r0b = run_train("--seed", "0")
    r1 = run_train("--seed", "1")
    assert r0.returncode == 0 and r0b.returncode == 0 and r1.returncode == 0

    def run_dir_of(res):
        line = next(l for l in res.stdout.splitlines() if l.startswith("run_id="))
        run_id = line.split("val_acc=")[0].replace("run_id=", "").strip()
        return ROOT / "runs" / run_id

    d0, d0b, d1 = run_dir_of(r0), run_dir_of(r0b), run_dir_of(r1)
    # метрики по эпохам совпадают побайтово (epoch_time — wall clock, не воспроизводится)
    assert _history_metrics(d0 / "history.csv") == _history_metrics(d0b / "history.csv")
    assert (d0 / "predictions.csv").read_text() == (d0b / "predictions.csv").read_text()
    assert _history_metrics(d0 / "history.csv") != _history_metrics(d1 / "history.csv")


def test_metrics_from_predictions():
    r = run_train("--seed", "0")
    assert r.returncode == 0
    run_id = next(l.split("val_acc=")[0].replace("run_id=", "").strip()
                  for l in r.stdout.splitlines() if l.startswith("run_id="))
    run_dir = ROOT / "runs" / run_id
    import csv, json
    with open(run_dir / "predictions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    val = [row for row in rows if row["split"] == "val"]
    acc = sum(1 for r_ in val if r_["y_true"] == r_["y_pred"]) / len(val)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert acc == pytest.approx(metrics["val_acc"], abs=1e-6)


def test_dirty_tree_rejected():
    marker = ROOT / "dirty_tmp_test.txt"
    marker.write_text("x", encoding="utf-8")
    try:
        with pytest.raises(SystemExit):
            harness.require_clean_tree()
    finally:
        marker.unlink()
