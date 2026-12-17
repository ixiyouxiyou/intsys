"""Reproduce transient failures inside the in-memory benchmark."""

import hashlib
import random

from agentdojo.functions_runtime import FunctionsRuntime


class FaultRuntime(FunctionsRuntime):
    """Track physical attempts, including automatic retries."""

    def __init__(
        self, functions, key, probability, writes, policy, limit, forced=None
    ):
        super().__init__(functions)
        self.key = key
        self.probability = probability
        self.writes = set(writes)
        self.policy = policy
        self.limit = limit
        self.forced = forced
        self.log = []

    def fault_at(self, number, is_write):
        if self.forced is not None:
            return self.forced.get(number)
        digest = hashlib.sha256(f"{self.key}:{number}".encode()).digest()
        rng = random.Random(int.from_bytes(digest, "big"))
        if rng.random() >= self.probability:
            return None
        return "B" if is_write and rng.random() < 0.5 else "A"

    def run_function(self, env, function, kwargs, raise_on_error=False):
        is_write = function in self.writes
        can_retry = self.policy == "P1" or (
            self.policy == "P2" and not is_write
        )
        for retry in range(3 if can_retry else 1):
            number = len(self.log) + 1
            if number > self.limit:
                return "", "ToolBudgetError: tool attempt limit reached"

            fault = self.fault_at(number, is_write)
            if fault == "A":
                result, error = "", "TemporaryError: service unavailable"
                executed = False
            else:
                result, error = super().run_function(env, function, kwargs)
                executed = error is None
                if fault == "B" and executed:
                    result, error = "", "TimeoutError: response lost"
            self.log.append(
                {
                    "attempt": number,
                    "retry": retry,
                    "tool": function,
                    "arguments": kwargs,
                    "fault": fault,
                    "executed": executed,
                    "write": is_write,
                    "error": error,
                }
            )
            if not (fault and error and can_retry):
                break

        if error and fault and is_write and self.policy == "P2":
            error += ". Action may have executed. Check state before retrying."
        return result, error
