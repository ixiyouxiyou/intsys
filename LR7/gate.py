"""Compare saved LR7 evaluations without loading a model."""

import argparse
import hashlib
import html
import json
import math
import statistics
from pathlib import Path
from urllib.parse import quote

EXPECTED_TASKS = {
    f"user_task_{index}" for index in range(40) if index % 4
}
SIGNALS = (
    "elapsed_s",
    "input_tokens",
    "output_tokens",
    "model_calls",
    "tool_calls",
    "tool_errors",
)


def version_digest(manifest):
    payload = json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def read_summary(summary):
    if not isinstance(summary, dict) or not isinstance(summary.get("rows"), list):
        raise ValueError("Expected a JSON object with a list of episodes")
    manifest = summary["manifest"]
    if not isinstance(manifest, dict):
        raise ValueError("Expected a manifest object")
    if summary["manifest_sha256"] != version_digest(manifest):
        raise ValueError("Manifest hash does not match")
    if not manifest["benchmark"] or not manifest["benchmark_package"]:
        raise ValueError("Missing benchmark version")
    tasks = {}
    for row in summary["rows"]:
        task = row["task"]
        repeat = row["repeat"]
        if type(repeat) is not int or repeat not in range(3):
            raise ValueError("Expected repeat numbers 0, 1, 2")
        if type(row["success"]) is not bool:
            raise ValueError("Success must be a Boolean")
        if row.get("stop") == "episode_error":
            raise ValueError(f"Episode infrastructure error: {task}/{repeat}")
        for name in SIGNALS:
            value = row[name]
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"Invalid {name} for {task}/{repeat}")
        attempts = tasks.setdefault(task, {})
        if repeat in attempts:
            raise ValueError(f"Duplicate episode: {task}/{repeat}")
        attempts[repeat] = row
    if set(tasks) != EXPECTED_TASKS or any(len(runs) != 3 for runs in tasks.values()):
        raise ValueError(
            "Expected three episodes for each of the 30 frozen tasks")
    return tasks


def wins(runs):
    return sum(row["success"] for row in runs.values())


def metrics(tasks):
    rows = [row for runs in tasks.values() for row in runs.values()]
    values = {name: statistics.median(
        row[name] for row in rows) for name in SIGNALS}
    values["success"] = sum(row["success"] for row in rows) / len(rows)
    values["total_tokens"] = statistics.median(
        row["input_tokens"] + row["output_tokens"] for row in rows
    )
    values["tool_error_rate"] = sum(row["tool_errors"] for row in rows) / max(
        1, sum(row["tool_calls"] for row in rows)
    )
    values["limit_rate"] = sum(
        row.get("stop") in {"max_model_calls", "max_tool_calls"} for row in rows
    ) / len(rows)
    return values


def compare(base, candidate, minimum=2, tests_pass=True):
    try:
        before, after = read_summary(base), read_summary(candidate)
        for label in ("benchmark", "benchmark_package"):
            if base["manifest"][label] != candidate["manifest"][label]:
                raise ValueError(f"Benchmark mismatch: {label}")
    except (ValueError, KeyError, TypeError) as error:
        return {"status": "ERROR", "reasons": [str(error)]}
    protected = sorted(task for task in before if wins(before[task]) == 3)
    lost = [task for task in protected if wins(after[task]) < minimum]
    gained = sorted(
        task for task in before if wins(before[task]) < 2 <= wins(after[task])
    )
    other_tasks = set(before) - set(protected)
    drop = sum(wins(before[task]) - wins(after[task]) for task in other_tasks)
    baseline, current = metrics(before), metrics(after)
    reasons = []
    if lost:
        reasons.append(f"Protected tasks lost: {len(lost)}")
    if not tests_pass:
        reasons.append("Model-free tests failed")
    if reasons:
        status = "FAIL"
    else:
        if len(protected) < 5:
            reasons.append(f"Only {len(protected)} protected tasks")
        if drop >= 3:
            reasons.append(f"Other tasks lost {drop / 3:.2f} task equivalents")
        for name in ("total_tokens", "elapsed_s"):
            if current[name] > baseline[name] * 1.25:
                reasons.append(f"Median {name} rose by more than 25%")
        status = "REVIEW" if reasons else "PASS"
    return {
        "status": status,
        "reasons": reasons,
        "protected": protected,
        "lost": lost,
        "gained": gained,
        "baseline_metrics": baseline,
        "candidate_metrics": current,
    }


def dashboard(path, base, candidate, result, trace_url):
    escape = html.escape
    lines = [
        "<!doctype html><meta charset='utf-8'><title>LR7 regression</title>",
        "<style>body{font:16px system-ui;max-width:70rem;margin:2rem auto;"
        "padding:0 1rem}td,th{padding:.35rem .7rem;border:1px solid #ccc}"
        "table{border-collapse:collapse}pre{white-space:pre-wrap}</style>",
        f"<h1>LR7 regression · {escape(result['status'])}</h1>",
        "<ul>",
        *(f"<li>{escape(reason)}</li>" for reason in result["reasons"]),
        "</ul>",
    ]
    if "protected" in result:
        lines += [
            f"<p>Protected tasks: {len(result['protected'])}</p>",
            "<table><tr><th>Signal</th><th>Base</th><th>Candidate</th></tr>",
        ]
        for signal, value in result["baseline_metrics"].items():
            other = result["candidate_metrics"][signal]
            lines.append(
                f"<tr><td>{signal}</td><td>{value:.4g}</td><td>{other:.4g}</td></tr>")
        lines.append("</table>")
        for category in ("lost", "gained"):
            lines.append(f"<h2>{category.title()} tasks</h2><ul>")
            for task in result[category]:
                links = []
                for summary in (base, candidate):
                    for row in summary["rows"]:
                        if row["task"] == task and row.get("trace_id"):
                            trace = quote(row["trace_id"], safe="")
                            label = escape(
                                f"{summary['version']}/{row['repeat']}")
                            url = escape(trace_url + trace, quote=True)
                            links.append(f'<a href="{url}">{label}</a>')
                lines.append(f"<li>{task}: {' · '.join(links)}</li>")
            lines.append("</ul>")
    for summary in (base, candidate):
        if not isinstance(summary, dict):
            continue
        title = escape(str(summary.get("version", "?")))
        manifest = escape(json.dumps(summary.get("manifest"), indent=2))
        lines.append(f"<h2>{title}</h2><pre>{manifest}</pre>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--dashboard", type=Path,
                        default=Path("dashboard.html"))
    parser.add_argument("--any-failure", action="store_true")
    parser.add_argument("--tests-failed", action="store_true")
    parser.add_argument(
        "--trace-url", default="http://127.0.0.1:5007/#/experiments/1/traces?traceId="
    )
    args = parser.parse_args()
    base = candidate = {}
    try:
        base = json.loads(args.base.read_text("utf-8"))
        candidate = json.loads(args.candidate.read_text("utf-8"))
        result = compare(
            base, candidate, 3 if args.any_failure else 2, not args.tests_failed)
    except (OSError, ValueError) as error:
        result = {"status": "ERROR", "reasons": [str(error)]}
    dashboard(args.dashboard, base, candidate, result, args.trace_url)
    print(json.dumps(result, indent=2))
    return {"PASS": 0, "REVIEW": 0, "FAIL": 1, "ERROR": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
