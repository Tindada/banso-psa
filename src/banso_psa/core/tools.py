from typing import Any, Protocol

from pydantic import BaseModel

from .models import ToolCall, ToolResult


class ToolProvider(Protocol):
    """Expose schemas and execute calls. Return ordinary errors and raise fatal ones."""

    def tools(self) -> list[dict[str, Any]]: ...

    async def execute(self, call: ToolCall) -> ToolResult: ...


def tool_schema(name: str, description: str, model: type[BaseModel]) -> dict[str, Any]:
    parameters = model.model_json_schema()
    parameters.pop("title", None)
    for prop in parameters.get("properties", {}).values():
        prop.pop("title", None)

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }
