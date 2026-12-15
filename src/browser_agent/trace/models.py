from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class Observation(BaseModel):
    url: str = ""
    title: str = ""
    snapshot: str = ""
    raw_length: int = 0
    truncated: bool = False
    tabs: list[str] = Field(default_factory=list)


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = ""


class ToolResult(BaseModel):
    tool_call_id: str
    name: str
    ok: bool
    content: str
    url_after: str | None = None
    title_after: str | None = None
    snapshot_after: str | None = None
    skipped: bool = False


class UsageStats(BaseModel):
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


class StepRecord(BaseModel):
    step: int
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    url: str = ""
    title: str = ""
    snapshot_chars: int = 0
    assistant_content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    usage: UsageStats = Field(default_factory=UsageStats)
    latency_ms: float = 0.0
    fatal_error: str | None = None


class RunSummary(BaseModel):
    run_id: str
    task: str
    model: str
    status: Literal["completed", "failed", "interrupted", "max_steps"]
    success: bool = False
    final_answer: str | None = None
    error: str | None = None
    steps: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cached_tokens: int = 0
    total_cost_usd: float = 0.0
    duration_s: float = 0.0
    run_dir: str = ""
