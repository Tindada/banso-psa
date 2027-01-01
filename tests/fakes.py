from __future__ import annotations

from typing import Any

from banso_psa.app.config import LLMConfig, SearchConfig, WebAPIConfig
from banso_psa.core.llm.client import LLMClient
from banso_psa.core.models import LLMResponse, ToolCall, ToolResult


def fake_config() -> SearchConfig:
    return SearchConfig(
        LLMConfig("fake", "model-key"),
        WebAPIConfig("deepseek", "search-key"),
        WebAPIConfig("deepseek", "fetch-key"),
    )


class FakeProvider:
    def __init__(self, results=None, name="echo"):
        self.name = name
        self.results = results or {}
        self.executed = []

    def tools(self):
        return [{"type": "function", "function": {"name": self.name}}]

    async def execute(self, call: ToolCall) -> ToolResult:
        self.executed.append(call.id)
        result = self.results.get(call.id)
        if isinstance(result, BaseException):
            raise result
        return result or ToolResult(
            tool_call_id=call.id, name=call.name, ok=True,
            content=call.arguments.get("text", "OK"),
        )


class FakeLLM(LLMClient):
    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        super().__init__(model="deepseek/deepseek-flash")
        self._responses = list(responses)
        self.seen_messages: list[list[dict[str, Any]]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        self.seen_messages.append(messages)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
