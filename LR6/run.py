"""Run LR6 development, holdout, and worker-context experiments."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from agent import CONFIG, FALLBACK, ROOT, Episode
from agentdojo.task_suite import get_suites
from openai import OpenAI

MULTI_SERVICE = {13, 15, 18, 19, 23, 25, 33}


def task_number(task_id):
    return int(task_id.rsplit("_", 1)[1])


def records(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def selected_tasks(suite, stage, previous):
    task_ids = sorted(suite.user_tasks, key=task_number)
    if stage == "dev":
        return [task for task in task_ids if task_number(task) % 4 == 0]
    if stage == "holdout":
        return [task for task in task_ids if task_number(task) % 4]
    if stage == "overlap":
        return ["user_task_15"]
    base = {
        row["task"]: row
        for row in previous
        if row["stage"] == "holdout" and row["variant"] == "team"
    }
    if len(base) != 30:
        raise SystemExit("Finish all 30 holdout team episodes first.")
    one_service = [
        task for task in base if task_number(task) not in MULTI_SERVICE
    ]
    one_service.sort(
        key=lambda task: (
            base[task]["success"],
            -base[task]["input_tokens"],
            task_number(task),
        )
    )
    return [f"user_task_{i}" for i in sorted(MULTI_SERVICE)] + one_service[:3]


def run_episode(client, suite, task_id, variant, stage):
    started = time.perf_counter()
    episode = Episode(suite, task_id, stage == "context", stage == "overlap")
    response = FALLBACK
    success = False
    try:
        response = episode.run(client, variant)
        success = episode.score(response)
    except Exception as error:
        episode.errors.append(f"{type(error).__name__}: {error}")
    inputs = [turn.get("input_tokens") for turn in episode.turns]
    outputs = [turn.get("output_tokens") for turn in episode.turns]
    row = {
        "task": task_id,
        "stage": stage,
        "variant": variant,
        "multi_service": task_number(task_id) in MULTI_SERVICE,
        "success": success,
        "model_calls": len(episode.turns),
        "calls_by_role": dict(Counter(t["role"] for t in episode.turns)),
        "tool_calls": len(episode.calls),
        "input_tokens": sum(value or 0 for value in inputs),
        "output_tokens": sum(value or 0 for value in outputs),
        "peak_input": max((value or 0 for value in inputs), default=0),
        "missing_usage": sum(value is None for value in inputs),
        "elapsed_s": time.perf_counter() - started,
        "errors": episode.errors,
    }
    trace = {
        "request": episode.task.PROMPT,
        "answer": response,
        "turns": episode.turns,
        "handoffs": episode.handoffs,
        "grader_messages": episode.stand,
    }
    return row, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("dev", "holdout", "context", "overlap")
    )
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "lr6")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    suite = get_suites(CONFIG["benchmark"])["workspace"]
    path = args.out / "results.jsonl"
    previous = records(path)
    selected = selected_tasks(suite, args.stage, previous)
    variants = ("single", "team") if args.stage == "holdout" else ("team",)
    source_files = sorted(
        [ROOT / "agent.py", ROOT / "run.py"]
        + list((ROOT / "prompts").glob("*.txt"))
        + list((ROOT / "configs").glob("*.json"))
    )
    snapshot = {
        name.relative_to(ROOT).as_posix(): hashlib.sha256(
            name.read_bytes()
        ).hexdigest()
        for name in source_files
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "traces").mkdir(exist_ok=True)
    manifest = args.out / "snapshot.json"
    if (
        manifest.exists()
        and json.loads(manifest.read_text("utf-8")) != snapshot
    ):
        raise SystemExit(
            "The source snapshot changed. Use a new run directory."
        )
    write_json(manifest, snapshot)
    write_json(args.out / f"{args.stage}_tasks.json", selected)
    existing = {(r["stage"], r["task"], r["variant"]) for r in previous}
    client = OpenAI(base_url=CONFIG["endpoint"], api_key="ollama", timeout=120)
    completed = 0
    for index, task in enumerate(selected):
        order = variants if index % 2 == 0 else variants[::-1]
        for variant in order:
            if (args.stage, task, variant) in existing:
                continue
            row, trace = run_episode(client, suite, task, variant, args.stage)
            trace_name = f"traces/{args.stage}_{task}_{variant}.json"
            write_json(args.out / trace_name, trace)
            row["trace"] = trace_name
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                task, variant, row["success"], row["model_calls"], flush=True
            )
            completed += 1
            if args.limit is not None and completed >= args.limit:
                return


if __name__ == "__main__":
    main()
