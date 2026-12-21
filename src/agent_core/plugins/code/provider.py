from pydantic import BaseModel, Field, ValidationError

from agent_core.models import ToolCall, ToolResult
from agent_core.tools import tool_schema

from .runtime import MontyRuntime


class ExecArgs(BaseModel, extra="forbid"):
    code: str = Field(min_length=1)


class CodeToolProvider:
    def __init__(self, runtime: MontyRuntime):
        self.runtime = runtime

    def tools(self) -> list[dict]:
        return [tool_schema(
            "exec",
            "Run Python in a persistent Monty session. Use print() for output. "
            "Expression results are ignored. Output is capped "
            "at 15000 characters per call. Top-level await and asyncio.gather are supported.",
            ExecArgs,
        )]

    async def execute(self, call: ToolCall) -> ToolResult:
        try:
            args = ExecArgs.model_validate(call.arguments)
        except ValidationError as exc:
            ok, content = False, str(exc)
        else:
            ok, content = await self.runtime.execute(args.code)
        return ToolResult(tool_call_id=call.id, name=call.name, ok=ok, content=content)
