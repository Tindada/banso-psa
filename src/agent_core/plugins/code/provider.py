from pydantic import BaseModel, Field, ValidationError

from agent_core.models import ToolCall, ToolResult
from agent_core.tools import tool_schema

from .runtime import EXEC_TIMEOUT, MAX_FILE_BYTES, SDK_TIMEOUT, MontyRuntime

EXEC_DESCRIPTION = (
    "Execute Python code in a persistent Monty environment. "
    "Variables, functions and files persist across calls within this task. "
    "Use open() or pathlib.Path to read and write files in a private in-memory filesystem "
    f"({MAX_FILE_BYTES // 1_000_000} MB total). The working directory is /.\n\n"
    "Use Python to inspect, filter, transform and aggregate stored data. "
    "Use print() to bring selected data into your conversation context. "
    "Other intermediate values stay in the Python environment. "
    "Expression results are ignored.\n\n"
    "Top-level await and asyncio.gather() are supported. "
    "Network access is only available through the provided SDK. "
    "Output is truncated at 15,000 characters per call. "
    f"Async SDK calls share a {SDK_TIMEOUT}-second deadline from the start of each exec. "
    "Exceeding it raises TimeoutError and preserves session state. "
    f"Each exec has a hard timeout of {EXEC_TIMEOUT} seconds."
)


class ExecArgs(BaseModel, extra="forbid"):
    code: str = Field(min_length=1)


class CodeToolProvider:
    def __init__(self, runtime: MontyRuntime):
        self.runtime = runtime

    def tools(self) -> list[dict]:
        return [tool_schema("exec", EXEC_DESCRIPTION, ExecArgs)]

    async def execute(self, call: ToolCall) -> ToolResult:
        try:
            args = ExecArgs.model_validate(call.arguments)
        except ValidationError as exc:
            return ToolResult(tool_call_id=call.id, name=call.name, ok=False, content=str(exc))

        ok, output = await self.runtime.execute(args.code)
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            ok=ok,
            content=output.content,
            meta={"output_chars": output.total_chars, "truncated": output.truncated},
        )
