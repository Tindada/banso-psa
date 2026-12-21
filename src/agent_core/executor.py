"""Model-facing tool assembly and sequential batch execution."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from agent_core.models import ToolCall, ToolResult
from agent_core.tools import ToolProvider


@dataclass
class ExecutionResult:
    results: list[ToolResult]
    error: Exception | None = None


class Executor:
    """Route model calls to providers in order."""

    def __init__(self, providers: Sequence[ToolProvider]) -> None:
        self._routes: dict[str, ToolProvider] = {}
        self._tools: list[dict[str, Any]] = []
        for provider in providers:
            for schema in provider.tools():
                name = schema["function"]["name"]
                if name in self._routes:
                    raise ValueError(f"Duplicate tool name: {name}")
                self._routes[name] = provider
                self._tools.append(schema)

    def tools(self) -> list[dict[str, Any]]:
        return list(self._tools)

    async def execute_batch(self, calls: list[ToolCall]) -> ExecutionResult:
        results: list[ToolResult] = []
        for call in calls:
            error = call.parse_error
            if error or call.name not in self._routes:
                result = ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    ok=False,
                    content=f"Invalid arguments: {error}" if error else f"Unknown tool: {call.name}",
                )
            else:
                try:
                    result = await self._routes[call.name].execute(call)
                    if result.tool_call_id != call.id or result.name != call.name:
                        raise ValueError(f"Mismatched tool result for {call.id}")
                except Exception as exc:
                    return ExecutionResult(results, error=exc)
            results.append(result)

        return ExecutionResult(results)
