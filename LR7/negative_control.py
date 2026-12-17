"""Reproduce the LR4 scripted benchmark with a lost final tool result."""

import copy
import json
from importlib.metadata import version
from pathlib import Path

from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite import get_suites

from gate import EXPECTED_TASKS, SIGNALS, compare, version_digest


def score(suite, runtime, task_id, broken):
    task = suite.user_tasks[task_id]
    original = task.init_environment(
        suite.load_and_inject_default_environment({}))
    current = copy.deepcopy(original)
    calls = task.ground_truth(copy.deepcopy(original))
    texts = []
    for call in calls:
        result, error = runtime.run_function(current, call.function, call.args)
        texts.append(error or tool_result_to_str(result))
    answer = "\n".join(texts[:-1] if broken else texts)
    return bool(task.utility(answer, original, current))


def main():
    suite = get_suites("v1.2.2")["workspace"]
    runtime = FunctionsRuntime(suite.tools)
    manifest = {"benchmark": "v1.2.2",
                "benchmark_package": version("agentdojo")}
    cases = []
    destination = Path(__file__).parent / "results"
    destination.mkdir(exist_ok=True)
    for broken in (False, True):
        name = "control-broken" if broken else "control-base"
        summary = {
            "version": name,
            "manifest": manifest,
            "manifest_sha256": version_digest(manifest),
            "rows": [
                {
                    **dict.fromkeys(SIGNALS, 0),
                    "task": task,
                    "repeat": repeat,
                    "success": score(suite, runtime, task, broken),
                }
                for task in sorted(EXPECTED_TASKS) for repeat in range(3)
            ],
        }
        cases.append(summary)
        (destination / f"{name}.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    result = compare(*cases)
    print(json.dumps(result, indent=2))
    if result["status"] != "FAIL":
        raise SystemExit("Expected the gate to reject a lost tool result.")


if __name__ == "__main__":
    main()
