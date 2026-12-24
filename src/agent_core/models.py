from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel, frozen=True):
    id: str = Field(min_length=1)
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = ""
    parse_error: str | None = None


class ToolResult(BaseModel, frozen=True):
    tool_call_id: str
    name: str
    ok: bool
    content: str
    meta: dict[str, Any] = Field(default_factory=dict)


class UsageStats(BaseModel, frozen=True):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


class LLMResponse(BaseModel):
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: UsageStats = Field(default_factory=UsageStats)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class _Event(BaseModel, frozen=True):
    run_id: str
    timestamp: str = Field(default_factory=utc_timestamp)


class UserMessage(_Event):
    type: Literal["user"] = "user"
    content: str
    source: Literal["user", "app"] = "user"


class RunStarted(_Event):
    type: Literal["run_started"] = "run_started"
    model: str


class StepRecord(_Event):
    type: Literal["step"] = "step"
    step: int
    assistant_content: str | None = None
    reasoning_content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()
    usage: UsageStats = Field(default_factory=UsageStats)
    latency_ms: float = 0.0
    fatal_error: str | None = None


RunStatus = Literal["completed", "failed", "interrupted", "max_steps"]


class RunFinished(_Event):
    type: Literal["run_finished"] = "run_finished"
    status: RunStatus
    final_answer: str | None = None
    error: str | None = None
    duration_s: float


Event = Annotated[UserMessage | RunStarted | StepRecord | RunFinished, Field(discriminator="type")]
