"""Reconcile saved traces, find first differences, and summarize tracing cost."""

import argparse
import itertools
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def comparable(step):
    if step["kind"] == "model":
        calls = step["calls"]
        return "model", calls, step["answer"]
    return (
        "tool", step["tool"], step["arguments"], step["response_sha256"]
    )


def first_difference(before, after):
    pairs = itertools.zip_longest(before, after)
    for index, (left, right) in enumerate(pairs, 1):
        if left is None or right is None or comparable(left) != comparable(right):
            return {"step": index, "base": left, "candidate": right}
    return None


def trace_cost(results):
    summaries = [load(results / f"debug-{state}.json") for state in ("off", "on")]
    before, after = [
        {row["task"]: row for row in summary["rows"]} for summary in summaries
    ]
    if before.keys() != after.keys():
        raise ValueError("Tracing controls must have identical tasks")
    return {
        "tasks": len(before),
        "off_median_s": statistics.median(r["elapsed_s"] for r in before.values()),
        "on_median_s": statistics.median(r["elapsed_s"] for r in after.values()),
        "changed_outcomes": [
            task for task in before if before[task]["success"] != after[task]["success"]
        ],
        "changed_tokens": [
            task for task in before
            if any(before[task][key] != after[task][key] for key in (
                "input_tokens", "output_tokens"
            ))
        ],
    }


def diagnose(results, runs, name):
    gate = load(results / f"{name}-gate.json")
    if gate["status"] == "ERROR":
        return []
    before = load(results / "base.json")["rows"]
    after = load(results / f"{name}.json")["rows"]
    base_rows = {(row["task"], row["repeat"]): row for row in before}
    if gate["lost"]:
        pairs = [
            (base_rows[row["task"], row["repeat"]], row)
            for row in after if row["task"] in gate["lost"] and not row["success"]
        ]
    else:
        def extra_tokens(row):
            base = base_rows[row["task"], row["repeat"]]
            return sum(
                row[key] - base[key] for key in ("input_tokens", "output_tokens")
            )

        worst = max(after, key=extra_tokens)
        pairs = [(base_rows[worst["task"], worst["repeat"]], worst)]
    findings = []
    for left, right in pairs:
        task, repeat = right["task"], right["repeat"]
        relative = f"{task}-{repeat}.json"
        baseline = load(runs / "base" / relative)["steps"]
        candidate = load(runs / name / relative)["steps"]
        first_trim = next(
            (
                {"step": index, **step}
                for index, step in enumerate(candidate, 1)
                if step["kind"] == "tool" and not step["error"]
                and step["original_chars"] > step["sent_chars"]
            ),
            None,
        )
        findings.append({
            "task": task,
            "repeat": repeat,
            "base_trace_id": left["trace_id"],
            "candidate_trace_id": right["trace_id"],
            "token_delta": sum(
                right[key] - left[key] for key in ("input_tokens", "output_tokens")
            ),
            "first_difference": first_difference(baseline, candidate),
            "first_trim": first_trim,
        })
    return findings


def verify_trace(database, trace_id, recorded):
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{database.resolve().as_posix()}")
    trace = mlflow.get_trace(trace_id)
    assert trace is not None
    root = trace.data.spans[0]
    children = sorted(trace.data.spans[1:], key=lambda item: item.start_time_ns)
    assert str(root.span_type) == "AGENT"
    assert len(children) == len(recorded)
    for item, step in zip(children, recorded):
        assert item.parent_id == root.span_id
        if step["kind"] == "tool":
            assert item.name == step["tool"]
        else:
            assert item.name == "chat"
            for key in ("input_tokens", "output_tokens"):
                assert item.attributes[f"gen_ai.usage.{key}"] == step[key]
    return {"trace_id": trace_id, "children": len(children), "status": "verified"}


def replay_lr4(database, archive):
    """Reconstruct one recorded LR4 episode without calling tools or a model."""
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{database.resolve().as_posix()}")
    mlflow.set_experiment("lr7")
    with archive.open(encoding="utf-8") as file:
        rows = (json.loads(line) for line in file)
        row = next(
            item for item in rows
            if item["strategy"] == "react" and item["task_id"] == "user_task_1"
        )
    expected = []
    with mlflow.start_span(name="archived LR4 episode", span_type="AGENT") as root:
        root.set_inputs({"task": row["task_id"], "source": "LR4 archive"})
        for turn in row["trace"]:
            usage = turn["usage"]
            token_counts = {
                "input_tokens": usage["prompt_tokens"],
                "output_tokens": usage["completion_tokens"],
            }
            with mlflow.start_span(name="chat", span_type="LLM") as chat:
                chat.set_inputs({"messages": turn["message_count"]})
                chat.set_attributes({
                    f"gen_ai.usage.{key}": value
                    for key, value in token_counts.items()
                })
            expected.append({"kind": "model", **token_counts})
            for call in turn["tool_calls"]:
                with mlflow.start_span(name=call["name"], span_type="TOOL") as tool:
                    tool.set_inputs(call["args"])
                    tool.set_outputs({
                        "chars": len(call.get("result") or ""),
                        "error": call.get("error"),
                    })
                expected.append({"kind": "tool", "tool": call["name"]})
        root.set_outputs({"success": row["success"]})
        mlflow.update_current_trace(tags={
            "task": row["task_id"], "version": "archived-lr4",
            "success": str(row["success"]).lower(), "source": "offline-replay"
        })
    mlflow.flush_trace_async_logging()
    for key in ("input_tokens", "output_tokens"):
        assert sum(step.get(key, 0) for step in expected) == row[key]
    return verify_trace(database, root.trace_id, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--runs", type=Path, default=ROOT / "formal-runs")
    parser.add_argument("--database", type=Path)
    parser.add_argument("--lr4-archive", type=Path)
    args = parser.parse_args()
    report = {"tracing_cost": trace_cost(args.results)}
    for name in ("trim", "fix", "descriptions"):
        if (args.results / f"{name}-gate.json").exists():
            report[name] = diagnose(args.results, args.runs, name)
    if args.database:
        rows = load(args.results / "debug-on.json")["rows"]
        row = max(rows, key=lambda item: item["tool_calls"])
        key = f"{row['task']}-{row['repeat']}.json"
        steps = load(args.runs / "debug-on" / key)["steps"]
        report["span_check"] = verify_trace(args.database, row["trace_id"], steps)
        if args.lr4_archive:
            report["lr4_replay"] = replay_lr4(args.database, args.lr4_archive)
        else:
            previous = args.results / "audit.json"
            if previous.exists() and "lr4_replay" in load(previous):
                report["lr4_replay"] = load(previous)["lr4_replay"]
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    (args.results / "audit.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
