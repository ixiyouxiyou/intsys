"""ЛР0: построение таблиц и рисунков отчёта из сохранённых артефактов (runs/, optuna.db).

    python report.py

Пишет report/tables.md и рисунки в report/figures/.
"""
from __future__ import annotations

import csv
import json
import os
import statistics
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna

from harness import RUNS_DIR, load_json

REPORT_DIR = Path(__file__).resolve().parent / "report"
FIG_DIR = REPORT_DIR / "figures"
BASE_CFG = "base.yaml"
BEST_CFG = "best.yaml"


# ---------- чтение артефактов ----------

def load_runs():
    runs = []
    if not RUNS_DIR.exists():
        return runs
    for d in sorted(RUNS_DIR.iterdir()):
        mp = d / "metadata.json"
        if not mp.exists():
            continue
        meta = load_json(mp)
        metrics = load_json(d / "metrics.json") if (d / "metrics.json").exists() else {}
        runs.append({"dir": d, "meta": meta, "metrics": metrics})
    return runs


def by_series_seed(runs, series, seed, config=None):
    out = []
    for r in runs:
        m = r["meta"]
        if m.get("series") != series or int(m.get("seed")) != seed:
            continue
        if config is not None and m.get("config") != config:
            continue
        out.append(r)
    return out


def preds_of(run, part):
    with open(run["dir"] / "predictions.csv", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["split"] == part]
    return {int(row["index"]): (int(row["y_true"]), int(row["y_pred"])) for row in rows}


def fixed_spoiled(a, b):
    """a -> b: сколько примеров b исправил (в a ошибка, в b верно) и испортил (наоборот)."""
    fixed = spoiled = 0
    for idx in a:
        ta, pa = a[idx]
        _, pb = b[idx]
        ac, bc = (pa == ta), (pb == ta)
        fixed += int(bc and not ac)
        spoiled += int(ac and not bc)
    return fixed, spoiled


def fmt_pct(x):
    return f"{x * 100:.2f}"


# ---------- эксперимент 1 ----------

def exp1(runs, out_lines):
    out_lines.append("## Эксперимент 1. Повторяемость и разброс\n")
    rows = []
    for seed in range(1, 6):
        rs = by_series_seed(runs, "base_seeds", seed)
        assert len(rs) == 1, f"base_seeds seed {seed}: найдено {len(rs)} запусков"
        r = rs[0]
        rows.append((seed, r["metrics"]["val_acc"], r["metrics"]["train_time"]))
    accs = [r[1] for r in rows]
    times = [r[2] for r in rows]

    out_lines.append("| seed | val_acc | время обучения, с |")
    out_lines.append("|---:|---:|---:|")
    for seed, acc, t in rows:
        out_lines.append(f"| {seed} | {fmt_pct(acc)} | {t:.3f} |")
    out_lines.append("")
    out_lines.append(f"- минимум точности: {fmt_pct(min(accs))}")
    out_lines.append(f"- медиана точности: {fmt_pct(statistics.median(accs))}")
    out_lines.append(f"- максимум точности: {fmt_pct(max(accs))}")
    out_lines.append(f"- медиана времени обучения: {statistics.median(times):.3f} с")
    out_lines.append("")

    # сравнение ошибок двух запусков с разными seed
    a = by_series_seed(runs, "base_seeds", 1)[0]
    b = by_series_seed(runs, "base_seeds", 2)[0]
    pa, pb = preds_of(a, "val"), preds_of(b, "val")
    fixed, spoiled = fixed_spoiled(pa, pb)
    n = len(pa)
    out_lines.append("Сравнение ошибок seed 1 и seed 2 на val "
                     f"({n} изображений): первый исправил {spoiled}, испортил {fixed} "
                     "относительно второго.")
    out_lines.append("")
    return rows


# ---------- эксперимент 2 ----------

def exp2(out_lines):
    out_lines.append("## Эксперимент 2. Поиск гиперпараметров\n")
    study = optuna.load_study(study_name="lr0_search", storage="sqlite:///optuna.db")
    df = study.trials_dataframe()

    state_counts = df["state"].value_counts().to_dict()
    out_lines.append("Число trial по состояниям:")
    out_lines.append("")
    out_lines.append("| состояние | число |")
    out_lines.append("|---|---:|")
    for st in ("COMPLETE", "PRUNED", "FAIL"):
        out_lines.append(f"| {st} | {state_counts.get(st, 0)} |")
    out_lines.append("")

    epochs_exec = sum(t.last_step if t.last_step is not None else 0 for t in study.trials)
    total_epochs = 40 * 30
    saved_epochs = total_epochs - epochs_exec
    out_lines.append(f"- выполнено эпох: {epochs_exec} из {total_epochs}")
    out_lines.append(f"- прунер сэкономил: {saved_epochs} эпох")
    out_lines.append("")

    best = study.best_trial
    out_lines.append(f"- лучший trial: номер {best.number}, val_acc {fmt_pct(best.value)}")
    out_lines.append(f"- параметры: {json.dumps(best.params, ensure_ascii=False)}")
    out_lines.append("")

    # рисунок: номер trial — точность, линия лучшего значения
    trial_nums = df["number"].tolist()
    vals = df["value"].tolist()
    states = df["state"].tolist()
    colors = {"COMPLETE": "C0", "PRUNED": "C1", "FAIL": "C3"}
    best_so_far = []
    running = float("-inf")
    for v in vals:
        if v == v:  # не NaN
            running = max(running, v)
        best_so_far.append(running if running != float("-inf") else float("nan"))

    plt.figure(figsize=(7, 4))
    plt.scatter(trial_nums, vals, c=[colors.get(s, "C2") for s in states], zorder=3)
    plt.plot(trial_nums, best_so_far, color="C0", linestyle="--", label="лучшее на текущий момент")
    plt.xlabel("номер trial")
    plt.ylabel("val_acc")
    plt.title("Поиск lr0_search: точность trial")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "exp2_trials.png", dpi=150)
    plt.close()

    # важность параметров
    try:
        imp = optuna.importance.get_param_importances(study)
        names = list(imp.keys())
        vals_imp = [imp[n] for n in names]
        plt.figure(figsize=(6, 4))
        plt.barh(names[::-1], vals_imp[::-1])
        plt.xlabel("важность")
        plt.title("Важность параметров (Optuna)")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "exp2_importance.png", dpi=150)
        plt.close()
    except Exception as e:  # importance может не считаться при малом числе COMPLETE
        print("importance skipped:", e)

    return study, best


# ---------- эксперимент 3 ----------

def exp3(runs, best, out_lines):
    out_lines.append("## Эксперимент 3. Честное сравнение\n")
    out_lines.append("| seed | base val | best val | base test | best test | Δ val (п.п.) | Δ test (п.п.) |")
    out_lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    dvals, dtests = [], []
    fixed_total = spoiled_total = 0
    for seed in range(101, 106):
        base_runs = by_series_seed(runs, "final", seed, config=BASE_CFG)
        best_runs = by_series_seed(runs, "final", seed, config=BEST_CFG)
        assert len(base_runs) == 1, f"final base seed {seed}: {len(base_runs)}"
        assert len(best_runs) == 1, f"final best seed {seed}: {len(best_runs)}"
        base, br = base_runs[0], best_runs[0]
        dv = br["metrics"]["val_acc"] - base["metrics"]["val_acc"]
        dt = br["metrics"]["test_acc"] - base["metrics"]["test_acc"]
        dvals.append(dv)
        dtests.append(dt)
        out_lines.append(
            f"| {seed} | {fmt_pct(base['metrics']['val_acc'])} | {fmt_pct(br['metrics']['val_acc'])} "
            f"| {fmt_pct(base['metrics']['test_acc'])} | {fmt_pct(br['metrics']['test_acc'])} "
            f"| {(dv * 100):+.2f} | {(dt * 100):+.2f} |"
        )
        f, s = fixed_spoiled(preds_of(base, "test"), preds_of(br, "test"))
        fixed_total += f
        spoiled_total += s
    out_lines.append("")
    for name, arr in (("val", dvals), ("test", dtests)):
        med = statistics.median(arr)
        out_lines.append(
            f"- Δ {name}: медиана {med * 100:+.2f} п.п., диапазон "
            f"[{min(arr) * 100:+.2f}, {max(arr) * 100:+.2f}] п.п."
        )
    out_lines.append(f"- на test суммарно по пяти seed: исправлено {fixed_total}, испорчено {spoiled_total}")
    out_lines.append("")

    # сравнение трёх чисел
    best_val_means = [by_series_seed(runs, "final", s, config=BEST_CFG)[0]["metrics"]["val_acc"]
                      for s in range(101, 106)]
    best_test_means = [by_series_seed(runs, "final", s, config=BEST_CFG)[0]["metrics"]["test_acc"]
                       for s in range(101, 106)]
    out_lines.append("Три числа для сравнения:")
    out_lines.append(f"- точность лучшего trial в поиске (val): {fmt_pct(best.value)}")
    out_lines.append(f"- средняя точность лучшей конфигурации на val (новые seed): "
                     f"{fmt_pct(statistics.mean(best_val_means))}")
    out_lines.append(f"- средняя точность лучшей конфигурации на test: "
                     f"{fmt_pct(statistics.mean(best_test_means))}")
    out_lines.append("")
    return dvals, dtests


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    lines = []
    exp1(runs, lines)
    study, best = exp2(lines)
    exp3(runs, best, lines)
    (REPORT_DIR / "tables.md").write_text("\n".join(lines), encoding="utf-8")

    import mlflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("lr0")
    with mlflow.start_run(run_name="report"):
        mlflow.log_artifact(str(REPORT_DIR / "tables.md"))
        mlflow.log_artifact(str(FIG_DIR / "exp2_trials.png"))
        mlflow.log_artifact(str(FIG_DIR / "exp2_importance.png"))

    print("\n".join(lines))


if __name__ == "__main__":
    main()
