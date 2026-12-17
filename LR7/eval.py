"""Evaluate LR5 ReAct with optional MLflow spans and tool output limits."""

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
import time
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlparse

import mlflow
from openai import OpenAI

ROOT = Path(__file__).resolve().parent
LR5 = ROOT.parent / "实验5"
if not LR5.is_dir():
    LR5 = ROOT.parent / "LR5"
sys.path.insert(0, str(LR5))
lr5 = importlib.import_module("evaluate")

VARIANTS = {
    "base": ("full", True, False),
    "aa": ("full", True, False),
    "trim": ("trim", True, False),
    "fix": ("marked", True, False),
    "descriptions": ("descriptions", True, False),
    "debug-off": ("full", False, True),
    "debug-on": ("full", True, True),
}


def digest(value):
    """Hash a stable JSON representation."""
    data = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def span(name, kind, enabled):
    """Create a span only when tracing is enabled for this run."""
    if enabled:
        return mlflow.start_span(name=name, span_type=kind)
    return nullcontext()


def strip_descriptions(value):
    """Remove schema descriptions while retaining types and field names."""
    if isinstance(value, dict):
        return {
            key: strip_descriptions(item)
            for key, item in value.items()
            if key != "description"
        }
    if isinstance(value, list):
        return [strip_descriptions(item) for item in value]
    return value


class Observation:
    """Instrument the existing LR5 API and in-memory tool runtime."""

    def __init__(self, client, mode, enabled):
        self.client = client
        self.mode = mode
        self.enabled = enabled
        self.steps = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.chat_call)
        )

    def chat_call(self, **kwargs):
        if self.mode == "descriptions":
            kwargs["tools"] = [
                {
                    **tool,
                    "function": {
                        **tool["function"],
                        "parameters": strip_descriptions(
                            tool["function"]["parameters"]
                        ),
                    },
                }
                for tool in kwargs["tools"]
            ]
        step = {"kind": "model", "model": kwargs["model"]}
        self.steps.append(step)
        with span("chat", "LLM", self.enabled) as item:
            if item:
                item.set_attributes({"gen_ai.request.model": kwargs["model"]})
            try:
                result = self.client.chat.completions.create(**kwargs)
            except Exception as error:
                step["error"] = type(error).__name__
                raise
            msg = result.choices[0].message
            usage = result.usage
            step.update(
                input_tokens=(usage.prompt_tokens or 0) if usage else 0,
                output_tokens=(usage.completion_tokens or 0) if usage else 0,
                calls=[
                    call.function.model_dump()
                    for call in (msg.tool_calls or [])
                ],
                answer=msg.content,
            )
            if item:
                item.set_outputs(step)
                item.set_attributes({
                    "gen_ai.usage.input_tokens": step["input_tokens"],
                    "gen_ai.usage.output_tokens": step["output_tokens"],
                })
            return result

    def runtime(self, base):
        """Return a runtime that observes only the synthetic workspace."""
        observation = self

        class ObservedRuntime(base):
            def run_function(self, env, function, kwargs, raise_on_error=False):
                with span(function, "TOOL", observation.enabled) as item:
                    if item:
                        item.set_inputs(kwargs)
                    result, error = super().run_function(
                        env, function, kwargs, raise_on_error
                    )
                    raw = json.dumps(result, ensure_ascii=False, default=str)
                    if observation.mode in {"trim", "marked"} and len(raw) > 2000:
                        marker = (
                            " [Truncated. Narrow the request.]"
                            if observation.mode == "marked"
                            else ""
                        )
                        prefix = raw[:2000 - len(marker)]
                        result = prefix + marker
                        while len(json.dumps(result, ensure_ascii=False)) > 2000:
                            prefix = prefix[:-1]
                            result = prefix + marker
                    sent = error or json.dumps(
                        result, ensure_ascii=False, default=str
                    )
                    step = {
                        "kind": "tool",
                        "tool": function,
                        "arguments": kwargs,
                        "original_chars": len(raw),
                        "sent_chars": len(sent),
                        "response_sha256": hashlib.sha256(sent.encode()).hexdigest(),
                        "error": error,
                    }
                    observation.steps.append(step)
                    if item:
                        item.set_outputs(step)
                    return result, error

        return ObservedRuntime


def system_manifest(config, tools, mode):
    repo = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    source = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__), LR5 / "evaluate.py", LR5 / "faults.py")
    }
    model_info = subprocess.check_output(
        ["ollama", "list"], encoding="utf-8"
    )
    model_line = next(
        line.split()[1] for line in model_info.splitlines()[1:]
        if line.split() and line.split()[0].split(":")[0] == config["model"]
    )
    server = subprocess.check_output(
        ["ollama", "--version"], encoding="utf-8"
    ).strip()
    return {
        "commit": repo,
        "code_sha256": source,
        "prompt_sha256": hashlib.sha256(lr5.PROMPT.encode()).hexdigest(),
        "tools_sha256": digest(tools),
        "config_sha256": digest({"config": config, "mode": mode}),
        "model": config["model"],
        "model_digest": model_line,
        "server": server,
        "benchmark": config["benchmark"],
        "benchmark_package": version("agentdojo"),
        "temperature": 0,
        "mode": mode,
    }


def evaluate(name, repeats):
    mode, enabled, debug = VARIANTS[name]
    config = lr5.CONFIG
    endpoint = urlparse(config["endpoint"])
    if endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise SystemExit("LR7 accepts only a local benchmark model.")
    client = OpenAI(base_url=config["endpoint"], api_key="ollama", timeout=90)
    suite = lr5.get_suites(config["benchmark"])["workspace"]
    task_ids = sorted(suite.user_tasks,
                      key=lambda task: int(task.split("_")[-1]))
    tasks = [
        task for task in task_ids
        if (int(task.split("_")[-1]) % 4 == 0) == debug
    ]
    if len(tasks) != (10 if debug else 30):
        raise SystemExit("Unexpected LR5 split size.")
    tools = lr5.definitions(suite.tools)
    if mode == "descriptions":
        tools = json.loads(json.dumps(tools))
        for tool in tools:
            function = tool["function"]
            function["parameters"] = strip_descriptions(function["parameters"])
    spec = system_manifest(config, tools, mode)
    directory = ROOT / "runs" / name
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / "episodes.jsonl"
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text("utf-8")) != spec:
        raise SystemExit(f"Version changed. Move the old run {directory}.")
    lr5.write_json(manifest, spec)
    rows = []
    if log.exists():
        rows = [json.loads(line)
                for line in log.read_text("utf-8").splitlines()]
    done = {(row["task"], row["repeat"]) for row in rows}
    if enabled:
        mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
        mlflow.set_experiment("lr7")
    for repeat in range(repeats):
        for task in tasks:
            if (task, repeat) in done:
                continue
            observation = Observation(client, mode, enabled)
            start = time.perf_counter()
            with span(f"episode {task}", "AGENT", enabled) as root:
                if root:
                    root.set_inputs({"task": task})
                runtime = observation.runtime(lr5.FaultRuntime)
                with patch.object(lr5, "FaultRuntime", runtime):
                    row, trace = lr5.episode(
                        observation, suite, task, repeat, 0, "P0", 0
                    )
                if root:
                    root.set_outputs({
                        "success": row["success"], "stop": row["stop"]
                    })
                    mlflow.update_current_trace(tags={
                        "task": task,
                        "version": name,
                        "run": str(repeat),
                        "success": str(row["success"]).lower(),
                    })
            row.update(
                task=task,
                repeat=repeat,
                trace_id=root.trace_id if root else None,
                tool_errors=sum(
                    bool(step.get("error")) for step in observation.steps
                    if step["kind"] == "tool"
                ),
                elapsed_s=time.perf_counter() - start,
            )
            trace_name = f"{task}-{repeat}.json"
            lr5.write_json(directory / trace_name, {
                "steps": observation.steps, "lr5": trace
            })
            with log.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
            print(
                f"{name} {len(rows)}: {task}/{repeat} {row['success']}",
                flush=True,
            )
    if enabled:
        mlflow.flush_trace_async_logging()
    lr5.write_json(directory / "summary.json", {
        "version": name,
        "manifest_sha256": digest(spec),
        "manifest": spec,
        "rows": [row for row in rows if row["repeat"] < repeats],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=VARIANTS, required=True)
    parser.add_argument("--runs", type=int)
    args = parser.parse_args()
    debug = VARIANTS[args.version][2]
    repeats = args.runs if args.runs is not None else (1 if debug else 3)
    if repeats < 1:
        parser.error("--runs must be positive")
    evaluate(args.version, repeats)


if __name__ == "__main__":
    main()
