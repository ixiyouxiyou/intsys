"""Проверки реализации (ЛР0, п. 3.4).

Запуск:
    py tests/test_harness.py        # или  pytest tests/ -q

Проверки не входят в таблицы отчёта; они выполняются до экспериментов.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.config import load_config  # noqa: E402
from harness.gitutil import require_clean_tree  # noqa: E402
from harness.trainer import accuracy  # noqa: E402


def test_accuracy():
    """Точность считается верно: [1,2,3,3] vs [1,2,3,4] -> 0.75."""
    assert accuracy([1, 2, 3, 3], [1, 2, 3, 4]) == 0.75


def test_lr_negative_rejected():
    """Конфигурация с lr=-1 отклоняется до начала обучения."""
    try:
        load_config(overrides=["train.lr=-1"])
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("lr=-1 must be rejected before training")


def test_clean_tree_guard():
    """Незакоммиченный файл должен останавливать итоговый запуск."""
    probe = ROOT / "tests" / "_dirty_probe.txt"
    probe.write_text("x", encoding="utf-8")
    try:
        try:
            require_clean_tree(allow_dirty=False)
        except SystemExit:
            pass
        else:
            raise AssertionError("clean-tree guard did not fire on a dirty tree")
    finally:
        probe.unlink(missing_ok=True)


def _runs(series):
    out = []
    for meta in (ROOT / "runs").glob("*/metadata.json"):
        d = json.loads(meta.read_text(encoding="utf-8"))
        if d.get("series") == series:
            out.append((d["start_time"], meta.parent))
    out.sort()
    return [d for _, d in out]


def _run_train(series, seed, eval_test=False):
    cmd = [
        sys.executable, "train.py",
        "--config", "configs/base.yaml",
        "--series", series,
        "--seed", str(seed),
        "--allow-dirty",
    ]
    if eval_test:
        cmd.append("--eval-test")
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise AssertionError(f"train.py failed:\n{r.stdout}\n{r.stderr}")
    return r


def test_metrics_recomputed_from_predictions():
    """val_acc из metrics.json совпадает с пересчётом из predictions.csv."""
    _run_train("tst_metrics", 0)
    d = _runs("tst_metrics")[-1]
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    with open(d / "predictions.csv", encoding="utf-8") as fh:
        preds = list(csv.DictReader(fh))
    val = [p for p in preds if p["split"] == "val"]
    recomputed = sum(1 for p in val if p["y_true"] == p["y_pred"]) / len(val)
    assert abs(recomputed - m["val_acc"]) < 1e-9, (recomputed, m["val_acc"])


def test_reproducible():
    """seed 0 дважды -> одинаковые файлы; seed 1 -> другие."""
    det = ["epoch", "train_loss", "val_loss", "val_acc"]

    _run_train("tst_rep", 0)
    _run_train("tst_rep", 0)
    a, b = _runs("tst_rep")[-2], _runs("tst_rep")[-1]

    assert (a / "predictions.csv").read_text() == (b / "predictions.csv").read_text()
    with open(a / "history.csv", encoding="utf-8") as fh:
        ha = list(csv.DictReader(fh))
    with open(b / "history.csv", encoding="utf-8") as fh:
        hb = list(csv.DictReader(fh))
    ha_det = [{k: r[k] for k in det} for r in ha]
    hb_det = [{k: r[k] for k in det} for r in hb]
    assert ha_det == hb_det, "seed 0 twice must produce identical history (deterministic cols)"

    _run_train("tst_rep", 1)
    c = _runs("tst_rep")[-1]
    with open(c / "history.csv", encoding="utf-8") as fh:
        hc = list(csv.DictReader(fh))
    hc_det = [{k: r[k] for k in det} for r in hc]
    assert ha_det != hc_det, "seed 1 must produce different history than seed 0"


def main():
    tests = [
        test_accuracy,
        test_lr_negative_rejected,
        test_clean_tree_guard,
        test_metrics_recomputed_from_predictions,
        test_reproducible,
    ]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {t.__name__}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} checks passed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
