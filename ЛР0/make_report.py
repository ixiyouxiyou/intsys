"""Build the LR0 report tables and figures from saved artifacts.

Reads ``runs/*``, the Optuna study (``optuna.db``) and MLflow, then writes:

    report/tables.md         — markdown tables used in REPORT.md
    report/summary.json      — structured numbers for the narrative
    report/figures/*.png     — search progress and parameter importance
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
REPORT = ROOT / "report"
FIG = REPORT / "figures"


# --------------------------------------------------------------------------- #
# loading helpers
# --------------------------------------------------------------------------- #
def load_runs() -> list:
    runs = []
    for meta in sorted(RUNS.glob("*/metadata.json")):
        d = json.loads(meta.read_text(encoding="utf-8"))
        d["_dir"] = meta.parent
        runs.append(d)
    return runs


def by_series(runs, series):
    return [r for r in runs if r.get("series") == series]


def metrics(run_dir):
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def read_history(run_dir):
    with open(run_dir / "history.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_predictions(run_dir):
    with open(run_dir / "predictions.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def md_table(headers, rows, float_fmt="{:.4f}") -> str:
    def fmt(x):
        if isinstance(x, float):
            return float_fmt.format(x)
        return str(x)

    lines = ["| " + " | ".join(str(h) for h in headers) + " |"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for r in rows:
        lines.append("| " + " | ".join(fmt(x) for x in r) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# experiment 1: repeatability and variance
# --------------------------------------------------------------------------- #
def exp1_repeatability(runs) -> dict:
    rep = sorted(by_series(runs, "rep"), key=lambda r: r["start_time"])
    out = {"n_runs": len(rep)}
    if len(rep) >= 2:
        a, b = rep[0]["_dir"], rep[1]["_dir"]
        pa = read_predictions(a)
        pb = read_predictions(b)
        ha = read_history(a)
        hb = read_history(b)
        det = ["epoch", "train_loss", "val_loss", "val_acc"]
        hist_same = all(
            {k: ha[i][k] for k in det} == {k: hb[i][k] for k in det}
            for i in range(len(ha))
        ) and len(ha) == len(hb)
        preds_same = pa == pb
        out.update(
            {
                "run_a": rep[0]["run_id"],
                "run_b": rep[1]["run_id"],
                "history_identical_deterministic_cols": hist_same,
                "predictions_identical": preds_same,
            }
        )
    return out


def exp1_base_seeds(runs) -> dict:
    rs = sorted(by_series(runs, "base_seeds"), key=lambda r: r["seed"])
    rows = []
    for r in rs:
        m = metrics(r["_dir"])
        rows.append((r["seed"], m["val_acc"], m["train_time_seconds"]))
    accs = [r[1] for r in rows]
    summary = {
        "seeds": [r[0] for r in rows],
        "val_accs": [r[1] for r in rows],
        "train_times": [r[2] for r in rows],
        "min": min(accs) if accs else None,
        "median": statistics.median(accs) if accs else None,
        "max": max(accs) if accs else None,
    }
    return summary, rows


def exp1_disagreement(runs, seed_a=1, seed_b=2) -> dict:
    rs = {r["seed"]: r for r in by_series(runs, "base_seeds")}
    if seed_a not in rs or seed_b not in rs:
        return {}
    pa = read_predictions(rs[seed_a]["_dir"])
    pb = read_predictions(rs[seed_b]["_dir"])
    by_index_a = {int(p["index"]): p for p in pa}
    by_index_b = {int(p["index"]): p for p in pb}
    a_correct_b_wrong = 0
    b_correct_a_wrong = 0
    both_correct = 0
    both_wrong = 0
    for idx in by_index_a:
        ca = by_index_a[idx]["y_true"] == by_index_a[idx]["y_pred"]
        cb = by_index_b[idx]["y_true"] == by_index_b[idx]["y_pred"]
        if ca and not cb:
            a_correct_b_wrong += 1
        elif cb and not ca:
            b_correct_a_wrong += 1
        elif ca and cb:
            both_correct += 1
        else:
            both_wrong += 1
    return {
        "seed_a": seed_a,
        "seed_b": seed_b,
        f"seed{seed_a}_correct_seed{seed_b}_wrong": a_correct_b_wrong,
        f"seed{seed_b}_correct_seed{seed_a}_wrong": b_correct_a_wrong,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
    }


# --------------------------------------------------------------------------- #
# experiment 2: hyperparameter search
# --------------------------------------------------------------------------- #
def exp2_search(study_name="lr0_search", storage="sqlite:///optuna.db") -> dict:
    import optuna

    study = optuna.load_study(study_name=study_name, storage=storage)
    df = study.trials_dataframe()
    df = df.sort_values("number").reset_index(drop=True)

    state_counts = Counter(df["state"].astype(str))
    n_completed = state_counts.get("COMPLETE", 0)
    n_pruned = state_counts.get("PRUNED", 0)
    n_fail = state_counts.get("FAIL", 0)

    # epochs actually executed: sum of history.csv length over trial run dirs
    trial_runs = {}
    for r in load_runs():
        tn = r.get("trial_number")
        if r.get("series") == "search" and tn is not None:
            trial_runs[int(tn)] = r["_dir"]

    executed = 0
    epoch_times = []
    for tn, d in trial_runs.items():
        h = read_history(d)
        executed += len(h)
        epoch_times.extend(float(x["epoch_time_seconds"]) for x in h)

    total_possible = len(df) * 30
    pruned_epochs = total_possible - executed
    mean_epoch = statistics.mean(epoch_times) if epoch_times else 0.0
    time_saved = pruned_epochs * mean_epoch

    # trial -> val accuracy (best so far)
    nums = df["number"].astype(int).values
    vals = df["value"].astype(float).values
    cum = np.fmax.accumulate(np.where(np.isnan(vals), -np.inf, vals))
    cum[cum == -np.inf] = np.nan

    FIG.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 3.6))
    plt.scatter(nums, vals, s=22, label="trial (COMPLETE)", zorder=3)
    plt.step(nums, cum, where="post", color="tab:orange", label="best so far")
    plt.xlabel("trial number")
    plt.ylabel("val accuracy")
    plt.title("Optuna search: val accuracy per trial")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "exp2_trials.png", dpi=150)
    plt.close()

    importances = optuna.importance.get_param_importances(study)
    if importances:
        names = list(importances.keys())
        values = list(importances.values())
        plt.figure(figsize=(6, 3.4))
        order = np.argsort(values)
        plt.barh([names[i] for i in order], [values[i] for i in order])
        plt.xlabel("importance")
        plt.title("Optuna parameter importance")
        plt.tight_layout()
        plt.savefig(FIG / "exp2_importance.png", dpi=150)
        plt.close()

    best = study.best_trial
    return {
        "n_total": len(df),
        "n_completed": n_completed,
        "n_pruned": n_pruned,
        "n_fail": n_fail,
        "epochs_possible": total_possible,
        "epochs_executed": executed,
        "epochs_pruned": pruned_epochs,
        "mean_epoch_seconds": mean_epoch,
        "time_saved_seconds": time_saved,
        "best_trial_number": best.number,
        "best_value": best.value,
        "best_params": best.params,
        "importances": {k: float(v) for k, v in importances.items()},
        "trials_figure": str(FIG / "exp2_trials.png"),
        "importance_figure": str(FIG / "exp2_importance.png"),
    }


# --------------------------------------------------------------------------- #
# experiment 3: honest comparison
# --------------------------------------------------------------------------- #
def exp3_final(runs) -> dict:
    base = {r["seed"]: r for r in by_series(runs, "final_base")}
    best = {r["seed"]: r for r in by_series(runs, "final_best")}
    seeds = sorted(set(base) & set(best))

    rows_val, rows_test = [], []
    deltas_val, deltas_test = [], []
    fixed_test = spoiled_test = 0

    for s in seeds:
        mb = metrics(base[s]["_dir"])
        mbest = metrics(best[s]["_dir"])
        dv = mbest["val_acc"] - mb["val_acc"]
        dt = mbest["test_acc"] - mb["test_acc"]
        rows_val.append((s, mb["val_acc"], mbest["val_acc"], dv))
        rows_test.append((s, mb["test_acc"], mbest["test_acc"], dt))
        deltas_val.append(dv)
        deltas_test.append(dt)

        pb = read_predictions(base[s]["_dir"])
        pbest = read_predictions(best[s]["_dir"])
        test_b = {int(p["index"]): p for p in pb if p["split"] == "test"}
        test_best = {int(p["index"]): p for p in pbest if p["split"] == "test"}
        for idx in test_b:
            cb = test_b[idx]["y_true"] == test_b[idx]["y_pred"]
            cbest = test_best[idx]["y_true"] == test_best[idx]["y_pred"]
            if cbest and not cb:
                fixed_test += 1
            elif cb and not cbest:
                spoiled_test += 1

    def summ(xs):
        return {
            "values": xs,
            "median": statistics.median(xs) if xs else None,
            "min": min(xs) if xs else None,
            "max": max(xs) if xs else None,
        }

    return {
        "seeds": seeds,
        "deltas_val": summ(deltas_val),
        "deltas_test": summ(deltas_test),
        "rows_val": rows_val,
        "rows_test": rows_test,
        "fixed_test": fixed_test,
        "spoiled_test": spoiled_test,
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()

    tables = []
    summary = {}

    rep = exp1_repeatability(runs)
    summary["repeatability"] = rep
    tables.append("## Эксперимент 1. Повторяемость\n")
    tables.append(
        f"- Два запуска seed 0: predictions.csv идентичны — **{rep.get('predictions_identical')}**, "
        f"детерминированные колонки history.csv идентичны — **{rep.get('history_identical_deterministic_cols')}**\n"
    )

    base_summary, base_rows = exp1_base_seeds(runs)
    summary["base_seeds"] = base_summary
    tables.append("\n### 1.2 Серия base_seeds (seed 1–5)\n")
    tables.append(
        md_table(
            ["seed", "val_acc", "train_time_s"],
            [(s, a, t) for s, a, t in base_rows],
        )
    )
    tables.append(
        f"\nСводка по val_acc: min={base_summary['min']:.4f}, "
        f"median={base_summary['median']:.4f}, max={base_summary['max']:.4f}\n"
    )

    disagree = exp1_disagreement(runs)
    summary["disagreement"] = disagree
    if disagree:
        tables.append("\n### 1.3 Сравнение ошибок двух seed\n")
        a, b = disagree["seed_a"], disagree["seed_b"]
        tables.append(
            md_table(
                ["метрика", "число изображений"],
                [
                    (f"seed{a} верно, seed{b} нет", disagree[f"seed{a}_correct_seed{b}_wrong"]),
                    (f"seed{b} верно, seed{a} нет", disagree[f"seed{b}_correct_seed{a}_wrong"]),
                    ("оба верно", disagree["both_correct"]),
                    ("оба нет", disagree["both_wrong"]),
                ],
            )
        )

    try:
        exp2 = exp2_search()
    except Exception as e:  # noqa: BLE001
        exp2 = {"error": repr(e)}
    summary["search"] = exp2
    if "error" not in exp2:
        tables.append("\n## Эксперимент 2. Поиск гиперпараметров\n")
        tables.append(
            md_table(
                ["состояние", "число trial"],
                [
                    ("COMPLETE", exp2["n_completed"]),
                    ("PRUNED", exp2["n_pruned"]),
                    ("FAIL", exp2["n_fail"]),
                ],
            )
        )
        tables.append(
            f"\n- Эпох выполнено: **{exp2['epochs_executed']}** из {exp2['epochs_possible']} "
            f"(прунер сэкономил {exp2['epochs_pruned']} эпох ≈ {exp2['time_saved_seconds']:.1f} c).\n"
        )
        tables.append(
            f"- Лучший trial #{exp2['best_trial_number']}, val_acc={exp2['best_value']:.4f}.\n"
        )
        tables.append(f"- Параметры: `{exp2['best_params']}`\n")
        tables.append("\n![trial — val_acc](figures/exp2_trials.png)\n")
        tables.append("\n![importance](figures/exp2_importance.png)\n")

    exp3 = exp3_final(runs)
    summary["final"] = exp3
    if exp3["seeds"]:
        tables.append("\n## Эксперимент 3. Честное сравнение\n")
        tables.append("\n### Δs на val\n")
        tables.append(
            md_table(
                ["seed", "acc_base", "acc_best", "Δ"],
                [(s, a, b, d) for s, a, b, d in exp3["rows_val"]],
            )
        )
        dv = exp3["deltas_val"]
        tables.append(
            f"\nΔ на val: median={dv['median']:.4f}, range=[{dv['min']:.4f}, {dv['max']:.4f}]\n"
        )
        tables.append("\n### Δs на test\n")
        tables.append(
            md_table(
                ["seed", "acc_base", "acc_best", "Δ"],
                [(s, a, b, d) for s, a, b, d in exp3["rows_test"]],
            )
        )
        dt = exp3["deltas_test"]
        tables.append(
            f"\nΔ на test: median={dt['median']:.4f}, range=[{dt['min']:.4f}, {dt['max']:.4f}]\n"
        )
        tables.append(
            f"\nЛучшая конфигурация исправила **{exp3['fixed_test']}** изображений test "
            f"и испортила **{exp3['spoiled_test']}** (суммарно по {len(exp3['seeds'])} seed).\n"
        )

    (REPORT / "tables.md").write_text("\n".join(tables), encoding="utf-8")
    (REPORT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    print("Wrote", REPORT / "tables.md")
    print("Wrote", REPORT / "summary.json")
    print("Wrote figures in", FIG)


if __name__ == "__main__":
    main()
