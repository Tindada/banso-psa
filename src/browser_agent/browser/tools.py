from __future__ import annotations

from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

from browser_agent.models import ToolCall


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GotoArgs(ToolArgs):
    url: str = Field(description="The full URL to navigate to (e.g. https://example.com).")

    @field_validator("url")
    @classmethod
    def validate_http_scheme(cls, value: str) -> str:
        parsed = urlparse(value.strip())
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise ValueError("URL must use http:// or https:// with a valid host.")
        return value.strip()


class ClickArgs(ToolArgs):
    ref: str = Field(description="Element ref ID from the latest page snapshot (e.g. 'e12').")
    description: str = Field(
        default="",
        description="Short human-readable description of the element being clicked.",
    )


class TypeArgs(ToolArgs):
    ref: str = Field(description="Input element ref ID from the latest page snapshot.")
    text: str = Field(description="Text to type into the input element.")
    submit: bool = Field(
        default=False,
        description="Whether to press Enter after typing.",
    )
    description: str = Field(
        default="",
        description="Short human-readable description of the input element.",
    )


class PressKeyArgs(ToolArgs):
    key: str = Field(
        description="Key name to press (e.g. 'Enter', 'Escape', 'Tab', 'ArrowDown')."
    )


class ScrollArgs(ToolArgs):
    direction: Literal["down", "up"] = Field(
        default="down",
        description="Scroll direction: 'down' or 'up'.",
    )
    amount: int = Field(
        default=600,
        ge=100,
        le=3000,
        description="Pixels to scroll.",
    )


class GoBackArgs(ToolArgs):
    pass


class SwitchTabArgs(ToolArgs):
    tab_index: int = Field(
        ge=0,
        description="Zero-based index of the browser tab to switch to.",
    )


class DoneArgs(ToolArgs):
    answer: str = Field(
        description="Final answer or summary of the completed task (or explanation if impossible)."
    )
    success: bool = Field(
        default=True,
        description="Whether the task was successfully completed.",
    )


TOOL_SPECS: dict[str, tuple[str, type[BaseModel]]] = {
    "goto": ("Navigate the current browser tab to a URL.", GotoArgs),
    "click": ("Click an interactive element identified by its ref ID.", ClickArgs),
    "type": ("Type text into an input element identified by its ref ID.", TypeArgs),
    "press_key": ("Press a keyboard key such as Enter, Escape, or Tab.", PressKeyArgs),
    "scroll": ("Scroll the current page up or down.", ScrollArgs),
    "go_back": ("Navigate back to the previous page in browser history.", GoBackArgs),
    "switch_tab": ("Switch to another open browser tab by its 0-based index.", SwitchTabArgs),
    "done": ("Finish the task and return the final answer to the user.", DoneArgs),
}

CONTEXT_SWITCH_TOOLS: frozenset[str] = frozenset({"goto", "go_back", "switch_tab"})


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Remove redundant Pydantic title metadata to keep tool schemas compact and cache-friendly."""
    cleaned = {k: v for k, v in schema.items() if k != "title"}
    if "properties" in cleaned and isinstance(cleaned["properties"], dict):
        cleaned["properties"] = {
            prop_name: {pk: pv for pk, pv in prop_val.items() if pk != "title"}
            for prop_name, prop_val in cleaned["properties"].items()
        }
    return cleaned


def get_openai_tools() -> list[dict[str, Any]]:
    """Return fixed OpenAI-format tool definitions derived from Pydantic models."""
    tools: list[dict[str, Any]] = []
    for name, (description, model_cls) in TOOL_SPECS.items():
        params = _clean_schema(model_cls.model_json_schema())
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": params,
                },
            }
        )
    return tools


def validate_tool_call(call: ToolCall) -> BaseModel:
    """Validate a ToolCall's name and arguments against its Pydantic model."""
    if call.parse_error:
        raise ValueError(call.parse_error)
    if call.name not in TOOL_SPECS:
        valid = ", ".join(TOOL_SPECS.keys())
        raise ValueError(f"Unknown tool '{call.name}'. Valid tools: {valid}")
    _, model_cls = TOOL_SPECS[call.name]
    return model_cls.model_validate(call.arguments)
