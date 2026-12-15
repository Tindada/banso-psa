from __future__ import annotations

import json
import time
from typing import Any

import litellm

from browser_agent.trace.models import LLMResponse, ToolCall, UsageStats


class LLMClient:
    """Thin async wrapper around litellm.acompletion (non-streaming)."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float = 60.0,
        num_retries: int = 3,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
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
            "tools": tools,
            "stream": False,
            "timeout": self.timeout,
            "num_retries": self.num_retries,
        }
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
        content = getattr(choice, "content", None)
        reasoning_content = getattr(choice, "reasoning_content", None)

        tool_calls: list[ToolCall] = []
        for tc in getattr(choice, "tool_calls", None) or []:
            raw_args = getattr(tc.function, "arguments", "") or "{}"
            safe_raw_args = "{}"
            try:
                parsed_args = json.loads(raw_args)
                if isinstance(parsed_args, dict):
                    safe_raw_args = raw_args
                else:
                    parsed_args = {"__invalid_json__": raw_args}
            except json.JSONDecodeError as exc:
                parsed_args = {"__json_error__": str(exc), "__raw__": raw_args}

            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=parsed_args,
                    raw_arguments=safe_raw_args,
                )
            )

        usage_obj = getattr(raw, "usage", None)
        prompt_tokens = getattr(usage_obj, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage_obj, "completion_tokens", 0) or 0

        cached_tokens = 0
        details = getattr(usage_obj, "prompt_tokens_details", None)
        if details is not None:
            cached_tokens = getattr(details, "cached_tokens", 0) or 0
        if not cached_tokens and usage_obj is not None:
            cached_tokens = getattr(usage_obj, "cache_read_input_tokens", 0) or 0

        try:
            cost_usd = float(litellm.completion_cost(completion_response=raw))
        except Exception:
            cost_usd = 0.0

        return LLMResponse(
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
            usage=UsageStats(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                cost_usd=round(cost_usd, 6),
                latency_ms=latency_ms,
            ),
        )
