"""Model-facing tool assembly and sequential batch execution."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent_core.tools import ToolProvider, tool_schema
from agent_core.models import ToolCall, ToolResult


class DoneArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(
        description="Final answer or summary of the completed task (or explanation if impossible)."
    )


@dataclass
class ExecutionResult:
    status: Literal["continue", "error", "done"]
    results: list[ToolResult]
    error: Exception | None = None
    answer: str | None = None


class Executor:
    """Route model calls to providers in order. Only a valid done ends a normal batch."""

    def __init__(self, providers: Sequence[ToolProvider]) -> None:
        self._routes: dict[str, ToolProvider] = {}
        self._tools: list[dict[str, Any]] = []
        for provider in providers:
            for schema in provider.tools():
                name = schema["function"]["name"]
                if name == "done" or name in self._routes:
                    raise ValueError(f"Duplicate tool name: {name}")
                self._routes[name] = provider
                self._tools.append(schema)
        self._tools.append(tool_schema("done", "Finish the task and return the final answer.", DoneArgs))

    def tools(self) -> list[dict[str, Any]]:
        return list(self._tools)

    async def execute_batch(self, calls: list[ToolCall]) -> ExecutionResult:
        results: list[ToolResult] = []
        answer = None
        for call in calls:
            result = ToolResult(tool_call_id=call.id, name=call.name, ok=False, content="")
            if answer is not None:
                result.skipped = True
                result.content = "Skipped: task already marked done"
            elif call.parse_error:
                result.content = f"Invalid arguments: {call.parse_error}"
            elif call.name == "done":
                try:
                    answer = DoneArgs.model_validate(call.arguments).answer
                except ValidationError as exc:
                    result.content = f"Invalid done arguments: {exc}"
                else:
                    result.ok = True
                    result.content = "Final answer recorded."
            elif call.name not in self._routes:
                result.content = f"Unknown tool: {call.name}"
            else:
                try:
                    result = await self._routes[call.name].execute(call)
                    if result.tool_call_id != call.id or result.name != call.name:
                        raise ValueError(f"Mismatched tool result for {call.id}")
                except Exception as exc:
                    return ExecutionResult("error", results, error=exc)
            results.append(result)

        return ExecutionResult("done" if answer is not None else "continue", results, answer=answer)
