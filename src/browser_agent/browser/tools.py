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
        value = value.strip()
        parsed = urlparse(value)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise ValueError("URL must use http:// or https:// with a valid host.")
        return value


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


TOOL_SPECS: dict[str, tuple[str, type[BaseModel]]] = {
    "goto": ("Navigate the current browser tab to a URL.", GotoArgs),
    "click": ("Click an interactive element identified by its ref ID.", ClickArgs),
    "type": ("Type text into an input element identified by its ref ID.", TypeArgs),
    "press_key": ("Press a keyboard key such as Enter, Escape, or Tab.", PressKeyArgs),
    "scroll": ("Scroll the current page up or down.", ScrollArgs),
    "go_back": ("Navigate back to the previous page in browser history.", GoBackArgs),
    "switch_tab": ("Switch to another open browser tab by its 0-based index.", SwitchTabArgs),
}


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


def get_openai_tools() -> list[dict[str, Any]]:
    return [tool_schema(name, desc, model) for name, (desc, model) in TOOL_SPECS.items()]


def validate_tool_call(call: ToolCall) -> BaseModel:
    """Validate a ToolCall's name and arguments against its Pydantic model."""
    if call.parse_error:
        raise ValueError(call.parse_error)
    if call.name not in TOOL_SPECS:
        valid = ", ".join(TOOL_SPECS)
        raise ValueError(f"Unknown tool '{call.name}'. Valid tools: {valid}")
    _, model_cls = TOOL_SPECS[call.name]
    return model_cls.model_validate(call.arguments)
