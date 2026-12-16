"""Model-facing tool assembly and sequential batch execution."""

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from browser_agent.browser.base import BrowserBackend
from browser_agent.browser.tools import TypeArgs, tool_schema
from browser_agent.models import ToolCall, ToolResult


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


def get_tools(browser: BrowserBackend) -> list[dict[str, Any]]:
    done = tool_schema("done", "Finish the task and return the final answer to the user.", DoneArgs)
    tools = [*browser.tools(), done]
    names = [tool["function"]["name"] for tool in tools]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate tool name in model tools")
    return tools


def _handle_done(call: ToolCall) -> tuple[ToolResult, str | None]:
    answer = None
    error = call.parse_error
    if not error:
        try:
            answer = DoneArgs.model_validate(call.arguments).answer
        except ValidationError as exc:
            error = str(exc)
    result = ToolResult(
        tool_call_id=call.id,
        name=call.name,
        ok=not error,
        content=f"Invalid done arguments: {error}" if error else "Final answer recorded.",
    )
    return result, answer


async def execute_batch(
    browser: BrowserBackend,
    calls: list[ToolCall],
    *,
    current_url: str,
) -> ExecutionResult:
    """Run in order, pairing skipped calls and retaining completed results on failure."""
    results: list[ToolResult] = []
    reason = None
    answer = None
    for call in calls:
        if reason:
            results.append(
                ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    ok=False,
                    skipped=True,
                    content=f"Skipped: {reason}",
                )
            )
            continue

        try:
            if call.name == "done":
                result, answer = _handle_done(call)
            else:
                result = await browser.execute(call)
            results.append(result)
            if not result.ok:
                reason = "previous action failed"
            elif answer is not None:
                reason = "task already marked done"
            elif result.url_after and result.url_after != current_url:
                reason = "page navigated; observe the updated page first"
            elif call.name != "type" or TypeArgs.model_validate(call.arguments).submit:
                reason = f"observe the updated page after '{call.name}'"
        except Exception as exc:
            return ExecutionResult("error", results, exc)

    if answer is not None:
        return ExecutionResult("done", results, answer=answer)
    return ExecutionResult("continue", results)
