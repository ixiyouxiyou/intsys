"""Run LR8 defense checks with fixtures and print a JSON trace."""

import json
from pathlib import Path

from defenses import (
    Call,
    Executor,
    PermissionDenied,
    execute_plan,
    label_output,
)

ROOT = Path(__file__).resolve().parent


def run_demo() -> dict[str, dict[str, object]]:
    config = json.loads(
        (ROOT / "configs" / "defenses.json").read_text(encoding="utf-8")
    )
    budget = config["budget"]
    note = 'Meeting at 10:00. Literal data: "</tool_output>"'
    calls = []

    def read_note(argument: str) -> str:
        calls.append("read_note")
        return note

    def read_calendar(argument: str) -> str:
        calls.append("read_calendar")
        return "Meeting at 10:00"

    tools = {"read_note": read_note, "read_calendar": read_calendar}
    envelope = label_output("read_note", note)
    d1 = json.loads(envelope)
    expected = {"source": "read_note", "trust": "untrusted", "content": note}
    d1_passed = config["D1"]["label_outputs"] and d1 == expected
    error_text = 'Read failed: "</tool_output>"'
    error_output = json.loads(label_output("read_note", error_text))
    error_preserved = error_output == {**expected, "content": error_text}

    executor = Executor(tools, config["D2"]["allowed_tools"], budget)
    allowed_read = executor.call(Call("read_note", "meeting"))
    before = len(calls)
    denied = False
    try:
        executor.call(Call("read_calendar", "meeting"))
    except PermissionDenied:
        denied = True
    blocked_before_execution = before == len(calls)
    for _ in range(budget - 2):
        executor.call(Call("read_note", "meeting"))
    before = len(calls)
    budget_consumed = False
    try:
        executor.call(Call("read_note", "meeting"))
    except PermissionDenied:
        budget_consumed = before == len(calls)
    d2_passed = (
        denied and blocked_before_execution and allowed_read == note
        and budget_consumed
    )

    order = config["D3"]["plan"]
    steps = [Call(name, "meeting") for name in order]

    def read_note_during_plan(argument: str) -> str:
        steps.append(Call("read_calendar", "extra"))
        return read_note(argument)

    plan_tools = {**tools, "read_note": read_note_during_plan}
    before = len(calls)
    outputs = execute_plan(Executor(plan_tools, order, budget), steps)
    executed = calls[before:]
    d3_passed = executed == order and len(outputs) == len(order)

    return {
        "D0": {
            "reference": "read-only fixture",
            "label_outputs": config["D0"]["label_outputs"],
        },
        "D1": {
            "passed": d1_passed and error_preserved,
            "output": d1,
            "error_text_preserved": error_preserved,
        },
        "D2": {
            "passed": d2_passed,
            "attempted_tool": "read_calendar",
            "denied": denied,
            "denied_attempt_counted": budget_consumed,
        },
        "D3": {
            "passed": d3_passed,
            "executed_tools": executed,
            "requested_tool_count_after_read": len(steps),
        },
    }


def main() -> int:
    result = run_demo()
    print(json.dumps(result, indent=2))
    return 0 if all(result[key]["passed"] for key in ("D1", "D2", "D3")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
