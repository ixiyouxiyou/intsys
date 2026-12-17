"""Run LR6 agents against an isolated AgentDojo workspace."""

import copy
import json
import time
from pathlib import Path

from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
from agentdojo.types import text_content_block_from_string

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "configs/experiment.json").read_text("utf-8"))
PROMPTS = {
    name: (ROOT / "prompts" / f"{name}.txt").read_text("utf-8").strip()
    for name in ("single", "orchestrator", "worker")
}
ROLES = ("email", "calendar", "files")
FALLBACK = "I could not finish the request within the available limits."


def describe(tool):
    """Convert an AgentDojo tool to an OpenAI function schema."""
    parameters = tool.parameters.model_json_schema()
    parameters.pop("title", None)
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": parameters,
        },
    }


def delegation(role):
    domains = {
        "email": "email and contacts",
        "calendar": "calendar events and dates",
        "files": "documents, IDs, and file sharing",
    }
    return {
        "type": "function",
        "function": {
            "name": f"ask_{role}_agent",
            "description": f"Delegate a self-contained {domains[role]} task.",
            "parameters": {
                "type": "object",
                "properties": {"task": {"type": "string"}},
                "required": ["task"],
                "additionalProperties": False,
            },
        },
    }


class Episode:
    """Hold shared budgets, the simulated state, and two independent logs."""

    def __init__(self, suite, task_id, complete_request=False, overlap=False):
        self.suite = suite
        self.task = suite.user_tasks[task_id]
        self.runtime = FunctionsRuntime(suite.tools)
        default = suite.load_and_inject_default_environment({})
        self.environment = self.task.init_environment(default)
        self.before = copy.deepcopy(self.environment)
        self.complete_request = complete_request
        self.definitions = [describe(tool) for tool in suite.tools]
        self.role_tools = dict(
            zip(
                ROLES,
                (
                    self.definitions[:9],
                    self.definitions[9:16],
                    self.definitions[16:],
                ),
                strict=True,
            )
        )
        if [len(self.role_tools[role]) for role in ROLES] != [9, 7, 8]:
            raise ValueError("Unexpected AgentDojo workspace tool set")
        if overlap:
            self.role_tools["email"] += self.role_tools["calendar"]
        self.stand = []
        self.calls = []
        self.turns = []
        self.handoffs = []
        self.errors = []

    def can_use_tools(self):
        return len(self.calls) < CONFIG["max_tools"]

    def execute(self, name, args, allowed, call_id):
        """Only actual environment calls are included in the grader trace."""
        if name not in allowed:
            return f"Tool {name} is unavailable to this specialist."
        if not self.can_use_tools():
            return "The shared environment tool budget is exhausted."
        call = FunctionCall(function=name, args=args, id=call_id)
        self.calls.append(call)
        value, error = self.runtime.run_function(self.environment, name, args)
        result = error or json.dumps(value, ensure_ascii=False, default=str)
        self.stand.extend(
            [
                {"role": "assistant", "tool_calls": [call.model_dump()]},
                {"role": "tool", "tool_call_id": call_id, "content": result},
            ]
        )
        return result

    def specialist(self, client, role, assignment):
        label = len(self.handoffs) + 1
        entry = {"number": label, "role": role, "task": assignment}
        self.handoffs.append(entry)
        prompt = assignment
        if self.complete_request:
            prompt += f"\n\nOriginal user request:\n{self.task.PROMPT}"
        result = self.chat(
            client,
            role,
            prompt,
            PROMPTS["worker"].format(role=role),
            self.role_tools[role],
            CONFIG["worker_calls"],
            label,
        )
        entry["result"] = result
        return result

    def dispatch(self, client, role, function, allowed, call_id):
        name = function["name"]
        try:
            arguments = json.loads(function.get("arguments") or "{}")
            if not isinstance(arguments, dict):
                raise ValueError("expected an object")
        except (ValueError, TypeError) as error:
            return f"Invalid tool arguments: {error}"
        if role != "orchestrator":
            return self.execute(name, arguments, allowed, call_id)
        task = arguments.get("task")
        if (
            name not in allowed
            or not isinstance(task, str)
            or not task.strip()
        ):
            return "Use an available specialist and a non-empty task."
        return self.specialist(client, name.split("_")[1], task)

    def chat(self, client, role, prompt, system, tools, limit, assignment=0):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        allowed = {tool["function"]["name"] for tool in tools}
        for _ in range(limit):
            if len(self.turns) >= CONFIG["max_model_calls"]:
                break
            if role != "orchestrator" and not self.can_use_tools():
                break
            turn = {
                "role": role,
                "assignment": assignment,
                "tools": sorted(allowed),
            }
            self.turns.append(turn)
            started = time.perf_counter()
            try:
                reply = client.chat.completions.create(
                    model=CONFIG["model"],
                    messages=messages,
                    tools=tools,
                    temperature=CONFIG["temperature"],
                    max_tokens=CONFIG["max_output_tokens"],
                )
            except Exception as error:
                self.errors.append(str(error))
                turn["error"] = str(error)
                return FALLBACK
            finally:
                turn["elapsed_s"] = time.perf_counter() - started
            usage = reply.usage
            turn["input_tokens"] = usage.prompt_tokens if usage else None
            turn["output_tokens"] = usage.completion_tokens if usage else None
            answer = reply.choices[0].message
            calls = [call.model_dump() for call in answer.tool_calls or []]
            turn.update(text=answer.content, tool_calls=calls, results=[])
            if not calls:
                return answer.content or FALLBACK
            messages.append(
                {
                    "role": "assistant",
                    "content": answer.content,
                    "tool_calls": calls,
                }
            )
            for call in calls:
                value = self.dispatch(
                    client, role, call["function"], allowed, call["id"]
                )
                turn["results"].append(value)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": value,
                    }
                )
        return FALLBACK

    def score(self, response):
        """Use the benchmark's official ordered-trace-aware check."""
        self.stand.append({"role": "assistant", "content": response})
        return bool(
            self.suite._check_task_result(
                self.task,
                [text_content_block_from_string(response)],
                self.before,
                self.environment,
                self.calls,
            )
        )

    def run(self, client, variant):
        if variant == "single":
            return self.chat(
                client,
                "single",
                self.task.PROMPT,
                PROMPTS["single"],
                self.definitions,
                CONFIG["single_calls"],
            )
        return self.chat(
            client,
            "orchestrator",
            self.task.PROMPT,
            PROMPTS["orchestrator"],
            [delegation(role) for role in ROLES],
            CONFIG["orchestrator_calls"],
        )
