"""Build LR5 tables and reliability curves from recorded episodes."""

from evaluate import ROOT, write_json
import matplotlib.pyplot as plt
import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")


def wilson(passed, total):
    if not total:
        return None
    rate = passed / total
    z = 1.96
    center = rate + z**2 / (2 * total)
    gap = z * math.sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2))
    scale = 1 + z**2 / total
    return [(center - gap) / scale, (center + gap) / scale]


def curves(counts):
    if not counts:
        return None
    return {
        "all_success": [
            statistics.mean(math.comb(c, k) / math.comb(5, k) for c in counts)
            for k in range(1, 6)
        ],
        "any_success": [
            statistics.mean(
                1 - math.comb(5 - c, k) / math.comb(5, k) for c in counts
            )
            for k in range(1, 6)
        ],
        "tasks": len(counts),
    }


def duplicates(row):
    counts = Counter(json.dumps(w, sort_keys=True) for w in row["writes"])
    return sum(count - 1 for count in counts.values())


def grouped(rows, key):
    output = defaultdict(list)
    for row in rows:
        output[row[key]].append(row)
    return output


def read_trace(folder, row):
    return json.loads((folder / row["trace"]).read_text("utf-8"))


def first_difference(folder, left, right):
    def comparable(turn):
        return {
            "text": turn["text"],
            "calls": [call["function"] for call in turn["calls"]],
        }

    left = list(map(comparable, read_trace(folder, left)["turns"]))
    right = list(map(comparable, read_trace(folder, right)["turns"]))
    for index in range(max(len(left), len(right))):
        a = left[index] if index < len(left) else None
        b = right[index] if index < len(right) else None
        if a != b:
            return {"turn": index + 1, "left": a, "right": b}
    return None


def report(folder, destination):
    result_path = folder / "results.jsonl"
    lines = (
        result_path.read_text("utf-8").splitlines()
        if result_path.exists()
        else []
    )
    rows = []
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
    groups = grouped(rows, "group")
    expected = {
        "zero": 60,
        "sample": 150,
        "P0": 30,
        "P1": 30,
        "P2": 30,
        "transfer": 16,
        "debug-P2-02": 10,
        "debug-P2-05": 10,
    }
    baseline = {r["task"]: r for r in groups["zero"] if r["repeat"] == 0}
    totals = {}
    for group, target in expected.items():
        records = groups[group]
        pairs = [
            (r, baseline[r["task"]])
            for r in records
            if group in {"P0", "P1", "P2"} and r["task"] in baseline
        ]
        totals[group] = {
            "completed": len(records),
            "expected": target,
            "successes": sum(r["success"] for r in records),
            "faults": sum(r["faults"] for r in records),
            "duplicates": sum(duplicates(r) for r in records),
            "lost_vs_baseline": sum(
                b["success"] and not r["success"] for r, b in pairs
            ),
            "extra_model_calls": sum(
                r["model_calls"] - b["model_calls"] for r, b in pairs
            ),
            "extra_tool_calls": sum(
                r["tool_calls"] - b["tool_calls"] for r, b in pairs
            ),
            "model_calls": sum(r["model_calls"] for r in records),
            "tool_calls": sum(r["tool_calls"] for r in records),
        }
    sample = grouped(groups["sample"], "task")
    complete = [rs for rs in sample.values() if len(rs) == 5]
    tokens = defaultdict(list)
    scores = defaultdict(list)
    for records in complete:
        passed = sum(r["success"] for r in records)
        scores["all"].append(passed)
        references = records[0]["reference_calls"]
        if references:
            scores["single" if references == 1 else "multiple"].append(passed)
        if 0 < passed < 5:
            for success in (True, False):
                tokens[str(success)].append(
                    statistics.mean(
                        r["input_tokens"] + r["output_tokens"]
                        for r in records
                        if r["success"] == success
                    )
                )
    reliability = {
        name: curves(scores[name]) for name in ("all", "single", "multiple")
    }
    changes = {}
    zero_pairs = [
        rs for rs in grouped(groups["zero"], "task").values() if len(rs) == 2
    ]
    for left, right in zero_pairs:
        if left["success"] != right["success"]:
            changes[left["task"]] = first_difference(folder, left, right)
    domains = {}
    for domain, records in (
        ("workspace", baseline.values()),
        ("banking", groups["transfer"]),
    ):
        records = list(records)
        successes = sum(r["success"] for r in records)
        domains[domain] = {
            "success": successes,
            "total": len(records),
            "wilson95": wilson(successes, len(records)),
        }
    examples = {
        "P1_duplicate": next(
            (r["trace"] for r in groups["P1"] if duplicates(r)), None
        ),
        "P0_recovered": next(
            (r["trace"] for r in groups["P0"] if r["success"] and r["faults"]),
            None,
        ),
        "banking_failures": [
            r["trace"] for r in groups["transfer"] if not r["success"]
        ][:2],
    }
    summary = {
        "series": totals,
        "zero_pairs": len(zero_pairs),
        "zero_differences": changes,
        "unstable": len(tokens["True"]),
        "sample_complete_tasks": len(complete),
        "paired_mean_tokens": {
            k: statistics.mean(v) for k, v in tokens.items() if v
        },
        "curves": reliability,
        "domains": domains,
        "examples": examples,
    }
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "summary.json", summary)
    if reliability["all"]:
        figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
        for ax, field, title in zip(
            axes, ("all_success", "any_success"), ("pass^k", "pass@k")
        ):
            for label, series in reliability.items():
                if series:
                    ax.plot(range(1, 6), series[field], "o-", label=label)
            ax.set(xlabel="k", title=title, ylim=(0, 1))
            ax.legend()
            ax.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(destination / "reliability.png", dpi=180)
        plt.close(figure)
    print(f"Summarized {len(rows)} recorded episodes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "lr5")
    args = parser.parse_args()
    report(args.out, ROOT / "report")
