"""Check retry behavior against the in-memory AgentDojo environment."""

import copy

from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.task_suite import get_suites

from evaluate import CONFIG, ROOT, write_json
from faults import FaultRuntime


def main():
    suite = get_suites(CONFIG["benchmark"])["workspace"]
    writes = CONFIG["write_tools"]
    env = suite.load_and_inject_default_environment({})
    runtime = FaultRuntime(suite.tools, "A", 1, writes, "P2", 15, {1: "A"})
    _, error = runtime.run_function(env, "get_current_day", {})
    assert error is None and len(runtime.log) == 2
    assert [row["executed"] for row in runtime.log] == [False, True]
    output = {"A_read": runtime.log}
    for policy, expected in (("P1", 2), ("P2", 1)):
        env = suite.load_and_inject_default_environment({})
        runtime = FaultRuntime(
            suite.tools, "B", 1, writes, policy, 15, {1: "B"}
        )
        original, _ = runtime.run_function(env, "get_sent_emails", {})
        runtime.log.clear()
        arguments = {
            "recipients": ["lr5@example.com"],
            "subject": "LR5 local simulation",
            "body": "Simulated message",
        }
        runtime.run_function(env, "send_email", arguments)
        attempts = copy.deepcopy(runtime.log)
        after, error = runtime.run_function(env, "get_sent_emails", {})
        assert error is None and len(after) - len(original) == expected
        output[f"B_{policy}"] = {
            "new_messages": expected,
            "attempts": attempts,
        }
    passed = 0
    for task_id, task in suite.user_tasks.items():
        env = task.init_environment(
            suite.load_and_inject_default_environment({})
        )
        before = copy.deepcopy(env)
        runtime = FaultRuntime(suite.tools, task_id, 0, writes, "P0", 100)
        replies = []
        for call in task.ground_truth(copy.deepcopy(before)):
            result, error = runtime.run_function(env, call.function, call.args)
            replies.append(error or tool_result_to_str(result))
        passed += bool(task.utility("\n".join(replies), before, env))
    assert passed == 36
    output["no_fault"] = {"passed": passed, "total": len(suite.user_tasks)}
    report = ROOT / "report"
    report.mkdir(exist_ok=True)
    write_json(report / "runtime_checks.json", output)
    print("A: 2 attempts. B: P1 added 2 emails, P2 added 1. No fault: 36/40.")


if __name__ == "__main__":
    main()
