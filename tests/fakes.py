from __future__ import annotations

from typing import Any

from browser_agent.browser.base import BrowserBackend
from browser_agent.browser.tools import get_openai_tools
from browser_agent.llm.client import LLMClient
from browser_agent.models import LLMResponse, Observation, ToolCall, ToolResult


class FakeBrowser(BrowserBackend):
    def __init__(self, observations: list[Observation], results: dict[str, ToolResult | BaseException]) -> None:
        self._observations = list(observations)
        self._results = results
        self.executed: list[str] = []

    async def __aenter__(self) -> FakeBrowser:
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        return None

    def tools(self) -> list[dict[str, Any]]:
        return get_openai_tools()

    async def observe(self) -> Observation:
        if self._observations:
            return self._observations.pop(0)
        return Observation(url="https://example.com", title="Example", snapshot="- link [ref=e1]")

    async def execute(self, call: ToolCall) -> ToolResult:
        self.executed.append(call.id)
        result = self._results[call.id]
        if isinstance(result, BaseException):
            raise result
        return result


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
