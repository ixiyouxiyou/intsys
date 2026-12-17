"""Rebuild LR6 comparison tables directly from saved episodes."""

import argparse
import csv
import json
import statistics
from pathlib import Path

from agent import ROOT
from run import MULTI_SERVICE, records, task_number

METRICS = (
    "model_calls",
    "input_tokens",
    "output_tokens",
    "elapsed_s",
    "peak_input",
)


def describe(rows):
    summary = {"total": len(rows), "success": sum(r["success"] for r in rows)}
    for metric in METRICS:
        values = [r[metric] for r in rows if not r["missing_usage"]]
        if metric in ("elapsed_s", "model_calls"):
            values = [r[metric] for r in rows]
        if values:
            summary[metric] = {
                "median": statistics.median(values),
                "min": min(values),
                "max": max(values),
                "n": len(values),
            }
    return summary


def paired(before, after):
    counts = {"0→0": 0, "0→1": 0, "1→0": 0, "1→1": 0}
    for task in before.keys() & after.keys():
        outcome = (
            f"{int(before[task]['success'])}→{int(after[task]['success'])}"
        )
        counts[outcome] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "lr6")
    parser.add_argument("--out", type=Path, default=ROOT / "report")
    args = parser.parse_args()
    rows = records(args.run / "results.jsonl")
    groups = {}
    comparisons = {}
    for group in ("all", "single_service", "multi_service"):
        subset = [
            row
            for row in rows
            if group == "all"
            or row["multi_service"] == (group == "multi_service")
        ]
        single = {
            r["task"]: r
            for r in subset
            if r["stage"] == "holdout" and r["variant"] == "single"
        }
        team = {
            r["task"]: r
            for r in subset
            if r["stage"] == "holdout" and r["variant"] == "team"
        }
        context = {r["task"]: r for r in subset if r["stage"] == "context"}
        common = set(context) & set(team)
        groups[group] = {
            "single": describe(list(single.values())),
            "team": describe(list(team.values())),
            "context_original": describe([team[k] for k in common]),
            "context_full": describe([context[k] for k in common]),
        }
        comparisons[group] = {
            "holdout": paired(single, team),
            "context": paired(team, context),
        }
    team = [
        row
        for row in rows
        if row["stage"] == "holdout" and row["variant"] == "team"
    ]
    review = [
        row
        for row in team
        if task_number(row["task"]) in MULTI_SERVICE and not row["success"]
    ]
    single_service = sorted(
        (row for row in team if not row["multi_service"]),
        key=lambda row: (row["success"], -row["input_tokens"]),
    )
    review.extend(single_service[:2])
    if len(review) < 4:
        expensive = sorted(team, key=lambda row: -row["input_tokens"])
        review.extend(row for row in expensive[:2] if row not in review)
    review_data = []
    for row in review:
        trace = json.loads((args.run / row["trace"]).read_text("utf-8"))
        review_data.append(
            {
                "task": row["task"],
                "success": row["success"],
                "request": trace["request"],
                "handoffs": trace["handoffs"],
                "answer": trace["answer"],
            }
        )
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "groups": groups,
        "transitions": comparisons,
        "review": review_data,
        "dev": describe([row for row in rows if row["stage"] == "dev"]),
        "overlap": describe(
            [row for row in rows if row["stage"] == "overlap"]
        ),
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (args.out / "metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            ["group", "variant", "metric", "n", "median", "min", "max"]
        )
        for group, variants in groups.items():
            for variant, metrics in variants.items():
                for metric in METRICS:
                    value = metrics.get(metric)
                    if value:
                        writer.writerow(
                            [
                                group,
                                variant,
                                metric,
                                value["n"],
                                value["median"],
                                value["min"],
                                value["max"],
                            ]
                        )
    print(
        json.dumps(
            {key: value for key, value in summary.items() if key != "review"}
        )
    )


if __name__ == "__main__":
    main()
