from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from browser_agent.browser.base import BrowserBackend
from browser_agent.browser.mcp_backend import parse_mcp_observation
from browser_agent.browser.tools import get_openai_tools, validate_tool_call
from browser_agent.context.builder import SimpleContextBuilder
from browser_agent.core.agent import BrowserAgent
from browser_agent.llm.client import LLMClient
from browser_agent.trace.models import (
    LLMResponse,
    Observation,
    ToolCall,
    ToolResult,
    UsageStats,
)


class FakeBrowser(BrowserBackend):
    def __init__(self, observations: list[Observation], results: dict[str, ToolResult]) -> None:
        self._observations = list(observations)
        self._results = results
        self.executed: list[str] = []

    async def __aenter__(self) -> FakeBrowser:
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        return None

    async def observe(self) -> Observation:
        if self._observations:
            return self._observations.pop(0)
        return Observation(url="https://example.com", title="Example", snapshot="- link [ref=e1]")

    async def execute(self, call: ToolCall) -> ToolResult:
        self.executed.append(call.id)
        return self._results[call.id]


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


def test_tool_schemas_and_validation() -> None:
    tools = get_openai_tools()
    names = [t["function"]["name"] for t in tools]
    assert names == [
        "goto",
        "click",
        "type",
        "press_key",
        "scroll",
        "go_back",
        "switch_tab",
        "done",
    ]
    for tool in tools:
        assert tool["type"] == "function"
        assert "parameters" in tool["function"]

    valid = validate_tool_call(ToolCall(id="1", name="click", arguments={"ref": "e5"}))
    assert valid.ref == "e5"  # type: ignore[attr-defined]

    with pytest.raises(ValidationError):
        validate_tool_call(ToolCall(id="2", name="click", arguments={}))

    with pytest.raises(ValueError, match="Unknown tool"):
        validate_tool_call(ToolCall(id="3", name="nonexistent", arguments={}))


def test_parse_mcp_observation_and_truncation() -> None:
    raw = (
        "### Page state\n"
        "- Page URL: https://news.ycombinator.com/\n"
        "- Page Title: Hacker News\n"
        "- Page Snapshot:\n"
        "```yaml\n"
        "- link \"Top Story\" [ref=e1]\n"
        "```\n"
    )
    obs = parse_mcp_observation(raw, max_chars=20)
    assert obs.url == "https://news.ycombinator.com/"
    assert obs.title == "Hacker News"
    assert obs.truncated is True
    assert "Snapshot truncated" in obs.snapshot


async def test_multi_tool_url_change_circuit_breaker_and_pairing(tmp_path: Path) -> None:
    browser = FakeBrowser(
        observations=[
            Observation(
                url="https://a.example",
                title="Page A",
                snapshot='- link "Go B" [ref=e1]\n- button "Other" [ref=e2]',
            )
        ],
        results={
            "call_1": ToolResult(
                tool_call_id="call_1",
                name="click",
                ok=True,
                content="OK | url=https://b.example | title=Page B",
                url_after="https://b.example",
                title_after="Page B",
                snapshot_after='- heading "Welcome to B" [ref=e10]',
            ),
            # call_2 should NOT be executed because call_1 navigated to a new URL
            "call_2": ToolResult(
                tool_call_id="call_2",
                name="click",
                ok=True,
                content="Should not run",
            ),
        },
    )
    llm = FakeLLM(
        responses=[
            LLMResponse(
                content="Click Go B then Other",
                reasoning_content="Need to navigate to Page B first.",
                tool_calls=[
                    ToolCall(id="call_1", name="click", arguments={"ref": "e1"}),
                    ToolCall(id="call_2", name="click", arguments={"ref": "e2"}),
                ],
                usage=UsageStats(prompt_tokens=100, completion_tokens=20, cached_tokens=50, cost_usd=0.001),
            ),
            LLMResponse(
                content="Now on Page B, finishing.",
                tool_calls=[
                    ToolCall(
                        id="call_3",
                        name="done",
                        arguments={"answer": "Reached Page B", "success": True},
                    )
                ],
                usage=UsageStats(prompt_tokens=120, completion_tokens=15, cached_tokens=90, cost_usd=0.001),
            ),
        ]
    )

    agent = BrowserAgent(
        browser=browser,
        llm=llm,
        context_builder=SimpleContextBuilder(),
        max_steps=5,
        runs_dir=tmp_path,
    )
    summary = await agent.run("Go to Page B")

    assert summary.status == "completed"
    assert summary.success is True
    assert summary.final_answer == "Reached Page B"
    assert summary.steps == 2
    assert summary.total_prompt_tokens == 220
    assert summary.total_cached_tokens == 140
    # call_2 was skipped after URL changed from a.example -> b.example
    assert browser.executed == ["call_1"]

    # Verify strict 1-to-1 tool_call_id pairing and reasoning_content passthrough on step 2
    step2_msgs = llm.seen_messages[1]
    assistant_msgs = [m for m in step2_msgs if m["role"] == "assistant"]
    assert assistant_msgs[0]["reasoning_content"] == "Need to navigate to Page B first."
    tool_msgs = [m for m in step2_msgs if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_1", "call_2"]
    assert "Skipped:" in tool_msgs[1]["content"]

    # Verify trace files persisted on disk
    run_dir = Path(summary.run_dir)
    lines = (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    saved_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved_summary["status"] == "completed"


async def test_fatal_error_persisted_by_trace_context_managers(tmp_path: Path) -> None:
    browser = FakeBrowser(
        observations=[Observation(url="https://a.example", title="A", snapshot="- text")],
        results={},
    )
    llm = FakeLLM(responses=[RuntimeError("API key invalid")])

    agent = BrowserAgent(browser=browser, llm=llm, max_steps=5, runs_dir=tmp_path)
    summary = await agent.run("Test failure handling")

    assert summary.status == "failed"
    assert summary.success is False
    assert summary.error is not None and "API key invalid" in summary.error
    assert summary.steps == 1

    run_dir = Path(summary.run_dir)
    step_json = json.loads((run_dir / "trajectory.jsonl").read_text(encoding="utf-8").strip())
    assert "API key invalid" in step_json["fatal_error"]
    summary_json = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_json["status"] == "failed"
