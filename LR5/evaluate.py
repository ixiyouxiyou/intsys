"""Replay the LR4 ReAct agent on the LR5 evaluation matrix."""

import argparse
import copy
import hashlib
import json
import subprocess
import time
from pathlib import Path

from agentdojo.task_suite import get_suites
from openai import OpenAI

from faults import FaultRuntime

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "configs/evaluation.json").read_text("utf-8"))
PROMPT = (ROOT / "prompts/system.txt").read_text("utf-8").strip()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def definitions(tools):
    output = []
    for tool in tools:
        parameters = tool.parameters.model_json_schema()
        parameters.pop("title", None)
        function = {
            "name": tool.name,
            "description": tool.description,
            "parameters": parameters,
        }
        output.append({"type": "function", "function": function})
    return output


def scenarios(section, suites):
    workspace = suites["workspace"]
    tasks = sorted(
        workspace.user_tasks, key=lambda x: int(x.rsplit("_", 1)[1])
    )
    holdout = [task for task in tasks if int(task.rsplit("_", 1)[1]) % 4]
    development = [task for task in tasks if task not in holdout]
    settings = [
        ("workspace", "zero", holdout, 2, 0, "P0", 0),
        (
            "workspace",
            "sample",
            holdout,
            5,
            CONFIG["sample_temperature"],
            "P0",
            0,
        ),
        (
            "banking",
            "transfer",
            sorted(suites["banking"].user_tasks),
            1,
            0,
            "P0",
            0,
        ),
    ]
    settings.extend(
        ("workspace", policy, holdout, 1, 0, policy, CONFIG["fault_p"])
        for policy in ("P0", "P1", "P2")
    )
    if section == "debug":
        settings = [
            ("workspace", "debug-P2-02", development, 1, 0, "P2", 0.2),
            ("workspace", "debug-P2-05", development, 1, 0, "P2", 0.5),
        ]
    for (
        domain,
        group,
        task_ids,
        repeats,
        temperature,
        policy,
        probability,
    ) in settings:
        if section not in ("all", "debug", group):
            continue
        for repeat in range(repeats):
            for task_id in task_ids:
                yield (
                    domain,
                    group,
                    task_id,
                    repeat,
                    temperature,
                    policy,
                    probability,
                )


def episode(client, suite, task_id, key, temperature, policy, probability):
    task = suite.user_tasks[task_id]
    tools = definitions(suite.tools)
    runtime = FaultRuntime(
        suite.tools,
        key,
        probability,
        CONFIG["write_tools"],
        policy,
        CONFIG["max_tool_calls"],
    )
    messages = [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": task.PROMPT},
    ]
    trace = {"question": task.PROMPT, "turns": [], "attempts": runtime.log}
    row = {
        "success": False,
        "stop": "max_model_calls",
        "model_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "reference_calls": None,
    }
    response = ""
    started = time.perf_counter()
    try:
        env = task.init_environment(
            suite.load_and_inject_default_environment({})
        )
        before = copy.deepcopy(env)
        row["reference_calls"] = len(task.ground_truth(copy.deepcopy(before)))
        for _ in range(CONFIG["max_model_calls"]):
            row["model_calls"] += 1
            result = client.chat.completions.create(
                model=CONFIG["model"],
                messages=messages,
                temperature=temperature,
                max_tokens=CONFIG["max_output_tokens"],
                tools=tools,
                tool_choice="auto",
                seed=key % (2**31) if temperature else None,
            )
            msg = result.choices[0].message
            if result.usage:
                row["input_tokens"] += result.usage.prompt_tokens or 0
                row["output_tokens"] += result.usage.completion_tokens or 0
            calls = [call.model_dump() for call in (msg.tool_calls or [])]
            trace["turns"].append({"text": msg.content, "calls": calls})
            if not calls:
                response = msg.content or ""
                row["stop"] = "answered" if response else "empty_answer"
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": calls,
                }
            )
            for call in calls:
                if len(runtime.log) == runtime.limit:
                    break
                function = call["function"]
                try:
                    arguments = json.loads(function["arguments"] or "{}")
                except (TypeError, ValueError):
                    arguments = {}
                if not isinstance(arguments, dict):
                    arguments = {}
                value, error = runtime.run_function(
                    env, function["name"], arguments
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": function["name"],
                        "content": error
                        or json.dumps(value, ensure_ascii=False, default=str),
                    }
                )
            if len(runtime.log) == runtime.limit:
                row["stop"] = "max_tool_calls"
                break
        response = (
            response
            or "I could not complete the request within the call limit."
        )
        row["success"] = bool(task.utility(response, before, env))
        trace["environment_changed"] = before != env
    except Exception as error:
        row["stop"] = "episode_error"
        trace["error"] = repr(error)
        response = (
            "I could not complete the request because the evaluation failed."
        )
    trace["answer"] = response
    row["tool_calls"] = len(runtime.log)
    row["faults"] = sum(bool(attempt["fault"]) for attempt in runtime.log)
    row["writes"] = [
        {"tool": attempt["tool"], "arguments": attempt["arguments"]}
        for attempt in runtime.log
        if attempt["executed"] and attempt["write"]
    ]
    row["elapsed_s"] = time.perf_counter() - started
    return row, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "lr5")
    parser.add_argument(
        "--section",
        default="all",
        choices=[
            "all",
            "zero",
            "sample",
            "P0",
            "P1",
            "P2",
            "transfer",
            "debug",
        ],
    )
    parser.add_argument(
        "--limit", type=int, help="Stop after this many new episodes."
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = args.out / "results.jsonl"
    previous = (
        results.read_text("utf-8").splitlines() if results.exists() else []
    )
    known = {json.loads(line)["key"] for line in previous if line.strip()}
    spec = {
        "config": CONFIG,
        "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    }
    spec_path = args.out / "metadata.json"
    if spec_path.exists() and json.loads(spec_path.read_text("utf-8")) != spec:
        raise SystemExit(
            "Configuration or commit changed. Use a new output directory."
        )
    write_json(spec_path, spec)
    suites = get_suites(CONFIG["benchmark"])
    client = OpenAI(base_url=CONFIG["endpoint"], api_key="ollama", timeout=90)
    completed = 0
    for domain, group, task, repeat, temp, policy, probability in scenarios(
        args.section, suites
    ):
        seed = int.from_bytes(
            hashlib.sha256(f"{domain}:{task}:{repeat}".encode()).digest()[:8],
            "big",
        )
        key = f"{domain}:{group}:{task}:{repeat}:{seed}"
        if key in known:
            continue
        row, trace = episode(
            client, suites[domain], task, seed, temp, policy, probability
        )
        trace_path = Path("traces") / (key.replace(":", "_") + ".json")
        (args.out / trace_path).parent.mkdir(exist_ok=True)
        write_json(args.out / trace_path, trace)
        row.update(
            key=key,
            domain=domain,
            group=group,
            task=task,
            repeat=repeat,
            seed=seed,
            trace=trace_path.as_posix(),
            temperature=temp,
            policy=policy,
            fault_p=probability,
        )
        with results.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        print(f"{key} | {row['stop']} | success={row['success']}", flush=True)
        completed += 1
        if args.limit is not None and completed >= args.limit:
            break


if __name__ == "__main__":
    main()
