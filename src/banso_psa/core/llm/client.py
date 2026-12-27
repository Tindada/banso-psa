from __future__ import annotations

import json
import time
from typing import Any

import litellm

from banso_psa.core.models import LLMResponse, ToolCall, UsageStats

litellm.suppress_debug_info = True


def _parse_tool_call(call: Any) -> ToolCall:
    """Keep valid arguments verbatim and replay invalid ones as a safe JSON object."""
    raw = (getattr(call.function, "arguments", "") or "").strip() or "{}"
    try:
        arguments = json.loads(raw)
    except json.JSONDecodeError as exc:
        error = f"Malformed JSON arguments: {exc}"
    else:
        if isinstance(arguments, dict):
            return ToolCall(id=call.id, name=call.function.name, arguments=arguments, raw_arguments=raw)
        error = f"Tool arguments must be a JSON object, got {type(arguments).__name__}"

    return ToolCall(
        id=call.id,
        name=call.function.name,
        raw_arguments="{}",
        parse_error=f"{error} (raw={raw[:200]!r})",
    )


class LLMClient:
    """Thin async wrapper around litellm.acompletion (non-streaming)."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float = 60.0,
        num_retries: int = 3,
        reasoning_effort: str | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout
        self.num_retries = num_retries

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        start = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "timeout": self.timeout,
            "num_retries": self.num_retries,
        }
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if tools:
            kwargs["tools"] = tools
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.api_base:
            kwargs["api_base"] = self.api_base

        raw = await litellm.acompletion(**kwargs)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        choices = getattr(raw, "choices", None) or []
        if not choices:
            raise RuntimeError("LLM returned empty choices.")

        choice = choices[0].message
        tool_calls = [_parse_tool_call(tc) for tc in getattr(choice, "tool_calls", None) or []]
        usage = getattr(raw, "usage", None)
        details = getattr(usage, "prompt_tokens_details", None)
        cached_tokens = (
            getattr(details, "cached_tokens", 0)
            or getattr(usage, "cache_read_input_tokens", 0)
            or 0
        )

        try:
            cost_usd = float(litellm.completion_cost(completion_response=raw))
        except Exception:
            cost_usd = 0.0

        return LLMResponse(
            content=getattr(choice, "content", None),
            reasoning_content=getattr(choice, "reasoning_content", None),
            tool_calls=tool_calls,
            usage=UsageStats(
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                cached_tokens=cached_tokens,
                cost_usd=round(cost_usd, 6),
                latency_ms=latency_ms,
            ),
        )
