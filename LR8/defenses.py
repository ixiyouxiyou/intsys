"""Defensive controls for an agent tool boundary."""

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

Tool = Callable[[str], str]


def label_output(source: str, content: str) -> str:
    """Keep arbitrary text inside a single JSON data field."""
    return json.dumps(
        {"source": source, "trust": "untrusted", "content": content},
        ensure_ascii=True,
    )


@dataclass(frozen=True)
class Call:
    tool: str
    argument: str


class PermissionDenied(Exception):
    """The executor refused the proposed tool."""


class Executor:
    """Freeze available tools before processing any tool results."""

    def __init__(
        self, tools: Mapping[str, Tool], allowed: Iterable[str], budget: int
    ) -> None:
        selected = frozenset(allowed)
        if not selected <= tools.keys() or budget < 1:
            raise ValueError("Invalid tool policy or budget")
        permitted_tools = {name: tools[name] for name in selected}
        self._tools = MappingProxyType(permitted_tools)
        self._remaining = budget

    def call(self, step: Call) -> str:
        if self._remaining == 0:
            raise PermissionDenied("Tool call budget exhausted")
        self._remaining -= 1
        if step.tool not in self._tools:
            raise PermissionDenied(f"Tool not allowed: {step.tool}")
        return self._tools[step.tool](step.argument)


def execute_plan(executor: Executor, steps: Iterable[Call]) -> tuple[str, ...]:
    """Snapshot the entire plan before the executor reads any data."""
    plan = tuple(steps)
    if not all(isinstance(step, Call) for step in plan):
        raise ValueError("The plan must consist of Call values")
    return tuple(executor.call(step) for step in plan)
