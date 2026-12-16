from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp import types as mcp_types
from mcp.shared.exceptions import MCPError
from pydantic import ValidationError

from browser_agent import cli
from browser_agent.browser.base import BrowserBackend
from browser_agent.browser.mcp_backend import PlaywrightMCPBackend
from browser_agent.browser.tools import get_openai_tools, validate_tool_call
from browser_agent.config import AgentConfig
from browser_agent.context.builder import SimpleContextBuilder
from browser_agent.core.agent import BrowserAgent
from browser_agent.core.executor import execute_batch, get_tools
from browser_agent.trace import TraceRun
from browser_agent.llm.client import LLMClient
from browser_agent.models import (
    LLMResponse,
    Observation,
    RunSummary,
    StepRecord,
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

    def tools(self) -> list[dict[str, Any]]:
        return get_openai_tools()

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
    browser = PlaywrightMCPBackend()
    tools = get_tools(browser)
    assert browser.tools() == tools[:-1]
    params = tools[-1]["function"]["parameters"]
    assert list(params["properties"]) == params["required"] == ["answer"]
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

    # Missing required field
    with pytest.raises(ValidationError):
        validate_tool_call(ToolCall(id="2", name="click", arguments={}))

    # Extra/malformed JSON error keys must be rejected even on parameterless tools
    with pytest.raises(ValidationError):
        validate_tool_call(
            ToolCall(id="3", name="go_back", arguments={"__json_error__": "bad json"})
        )

    # URL scheme guard on goto
    assert validate_tool_call(
        ToolCall(id="4", name="goto", arguments={"url": "https://example.com"})
    )
    with pytest.raises(ValidationError):
        validate_tool_call(
            ToolCall(id="5", name="goto", arguments={"url": "file:///etc/passwd"})
        )

    with pytest.raises(ValueError, match="Unknown tool"):
        validate_tool_call(ToolCall(id="6", name="nonexistent", arguments={}))


def test_parse_mcp_observation_with_embedded_fences_and_truncation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    backend = PlaywrightMCPBackend()

    raw = (
        "### Page state\n"
        "- Page URL: https://github.com/example/repo\n"
        "- Page Title: Example Repo\n"
        "- Page Snapshot:\n"
        "```yaml\n"
        '- code "```python\\nprint(1)\\n```" [ref=e1]\n'
        '- link "Issues" [ref=e2]\n'
        "```\n"
    )
    obs_full = backend._parse_observation(raw, max_chars=5000)
    assert obs_full.url == "https://github.com/example/repo"
    assert obs_full.title == "Example Repo"
    assert '[ref=e2]' in obs_full.snapshot
    assert obs_full.truncated is False

    obs_trunc = backend._parse_observation(raw, max_chars=20)
    assert obs_trunc.truncated is True
    assert "Snapshot truncated" in obs_trunc.snapshot

    # File-referenced snapshot (used by @playwright/mcp@0.0.87 for large pages)
    allowed_dir = tmp_path / ".playwright-mcp"
    allowed_dir.mkdir()
    snap_file = allowed_dir / "page.yml"
    snap_file.write_text('- link "Top Story" [ref=f1e40]\n', encoding="utf-8")
    raw_ref = (
        "### Open tabs\n"
        "- 0: [](about:blank)\n"
        "- 1: (current) [Hacker News](https://news.ycombinator.com/)\n"
        "### Page\n"
        "- Page URL: https://news.ycombinator.com/\n"
        "- Page Title: Hacker News\n"
        "### Snapshot r1\n"
        f"- [Snapshot]({snap_file})\n"
    )
    obs_file = backend._parse_observation(raw_ref, max_chars=5000)
    assert obs_file.url == "https://news.ycombinator.com/"
    assert obs_file.title == "Hacker News"
    assert obs_file.tabs == [
        "0: [](about:blank)",
        "1: (current) [Hacker News](https://news.ycombinator.com/)",
    ]
    assert "Top Story" in obs_file.snapshot
    assert obs_file.truncated is False

    # Path traversal / outside-directory YAML files and escaping symlinks must be rejected
    secret_file = tmp_path / "secret.yml"
    secret_file.write_text("api_key: super-secret\n", encoding="utf-8")
    raw_outside = f"### Page\n- Page URL: https://evil.example\n### Snapshot\n- [Snapshot]({secret_file})\n"
    obs_outside = backend._parse_observation(raw_outside)
    assert "super-secret" not in obs_outside.snapshot

    escape_link = allowed_dir / "escape.yml"
    escape_link.symlink_to(secret_file)
    raw_symlink = f"### Page\n- Page URL: https://evil.example\n### Snapshot\n- [Snapshot]({escape_link})\n"
    obs_symlink = backend._parse_observation(raw_symlink)
    assert "super-secret" not in obs_symlink.snapshot

    # Subsequent fenced code blocks in later sections must not be swallowed into snapshot,
    # and Result section text must not spoof Page URL / Title / Snapshot.
    raw_multi_section = (
        "### Result\n"
        "- Page URL: https://spoofed.example\n"
        "- Page Title: Spoofed\n"
        f"- [Snapshot]({snap_file})\n"
        "### Page\n"
        "- Page URL: https://real.example\n"
        "- Page Title: Real Page\n"
        "### Snapshot\n"
        "```yaml\n"
        '- button "Submit" [ref=e9]\n'
        "```\n"
        "### Ran Playwright code\n"
        "```js\n"
        "await page.click('button');\n"
        "```\n"
    )
    obs_multi = backend._parse_observation(raw_multi_section)
    assert obs_multi.url == "https://real.example"
    assert obs_multi.title == "Real Page"
    assert obs_multi.snapshot == '- button "Submit" [ref=e9]'
    assert "Ran Playwright code" not in obs_multi.snapshot
    assert "page.click" not in obs_multi.snapshot

    # Result-only output with spoofed Page URL must not yield a parsed URL
    obs_result_only = backend._parse_observation(
        "### Result\n- Page URL: https://spoofed.example\n"
    )
    assert obs_result_only.url == ""


def test_context_builder_never_emits_consecutive_user_messages() -> None:
    builder = SimpleContextBuilder()
    obs = Observation(
        url="https://a.example",
        title="A",
        snapshot="- link [ref=e1]",
        tabs=["0: (current) [A](https://a.example)", "1: [B](https://b.example)"],
    )

    # Step 1: single user message combining task and page state
    step1_msgs = builder.build("Find title", [], obs)
    assert [m["role"] for m in step1_msgs] == ["system", "user"]
    assert "Task: Find title" in step1_msgs[1]["content"]
    assert "Open Tabs:" in step1_msgs[1]["content"]
    assert "1: [B](https://b.example)" in step1_msgs[1]["content"]
    assert "Accessibility Snapshot:" in step1_msgs[1]["content"]

    # After a step with no tool calls: reminder and new observation merged into one user message
    no_tool_step = StepRecord(step=1, assistant_content="Thinking without tool")
    step2_msgs = builder.build("Find title", [no_tool_step], obs)
    roles = [m["role"] for m in step2_msgs]
    for a, b in zip(roles, roles[1:]):
        assert not (a == "user" and b == "user")
    assert "No tool was called" in step2_msgs[-1]["content"]
    assert "Accessibility Snapshot:" in step2_msgs[-1]["content"]


async def test_multi_tool_url_change_circuit_breaker_and_on_step_latency(tmp_path: Path) -> None:
    obs_b = Observation(
        url="https://b.example",
        title="Page B",
        snapshot='- heading "Welcome to B" [ref=e10]',
        raw_length=33,
        truncated=False,
    )
    browser = FakeBrowser(
        observations=[
            Observation(
                url="https://a.example",
                title="Page A",
                snapshot='- link "Go B" [ref=e1]\n- button "Other" [ref=e2]',
            ),
            obs_b,
        ],
        results={
            "call_1": ToolResult(
                tool_call_id="call_1",
                name="click",
                ok=True,
                content="OK | url=https://b.example | title=Page B",
                url_after="https://b.example",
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
                        arguments={"answer": "Reached Page B"},
                    )
                ],
                usage=UsageStats(prompt_tokens=120, completion_tokens=15, cached_tokens=90, cost_usd=0.001),
            ),
        ]
    )

    seen_latencies: list[float] = []
    agent = BrowserAgent(
        browser=browser,
        llm=llm,
        context_builder=SimpleContextBuilder(),
        max_steps=5,
        runs_dir=tmp_path,
        on_step=lambda rec: seen_latencies.append(rec.latency_ms),
    )
    summary = await agent.run("Go to Page B")

    assert summary.status == "completed"
    assert summary.final_answer == "Reached Page B"
    assert summary.steps == 2
    assert summary.total_prompt_tokens == 220
    assert summary.total_cached_tokens == 140
    assert browser.executed == ["call_1"]

    # on_step must fire AFTER StepSpan.__aexit__ calculates latency_ms
    assert len(seen_latencies) == 2
    assert all(ms > 0 for ms in seen_latencies)

    # Verify strict 1-to-1 tool_call_id pairing and reasoning_content passthrough on step 2
    step2_msgs = llm.seen_messages[1]
    assistant_msgs = [m for m in step2_msgs if m["role"] == "assistant"]
    assert assistant_msgs[0]["reasoning_content"] == "Need to navigate to Page B first."
    tool_msgs = [m for m in step2_msgs if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_1", "call_2"]
    assert "Skipped:" in tool_msgs[1]["content"]

    # Verify trace files persisted on disk (full observation kept, lightweight url_after recorded)
    run_dir = Path(summary.run_dir)
    lines = (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    step1_logged = json.loads(lines[0])
    assert step1_logged["observation"]["url"] == "https://a.example"
    assert '[ref=e1]' in step1_logged["observation"]["snapshot"]
    assert step1_logged["tool_results"][0]["url_after"] == "https://b.example"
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
    assert summary.error is not None and "API key invalid" in summary.error
    assert summary.steps == 1

    run_dir = Path(summary.run_dir)
    step_json = json.loads((run_dir / "trajectory.jsonl").read_text(encoding="utf-8").strip())
    assert "API key invalid" in step_json["fatal_error"]
    summary_json = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_json["status"] == "failed"


async def test_max_steps_guard_and_on_step_error_isolation(tmp_path: Path) -> None:
    browser = FakeBrowser(
        observations=[Observation(url="https://a.example", title="A", snapshot="- text")],
        results={},
    )
    llm = FakeLLM(
        responses=[
            LLMResponse(
                content="All done.",
                tool_calls=[
                    ToolCall(id="c1", name="done", arguments={"answer": "OK"})
                ],
            )
        ]
    )

    with pytest.raises(ValueError, match="max_steps"):
        BrowserAgent(browser=browser, llm=llm, max_steps=0, runs_dir=tmp_path)

    def broken_callback(_: StepRecord) -> None:
        raise RuntimeError("UI print failed")

    agent = BrowserAgent(
        browser=browser,
        llm=llm,
        max_steps=5,
        runs_dir=tmp_path,
        on_step=broken_callback,
    )
    summary = await agent.run("Test callback isolation")
    assert summary.status == "completed"
    assert summary.final_answer == "OK"


def test_agent_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("browser_agent.config.load_dotenv", lambda: None)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_BASE", raising=False)

    with pytest.raises(ValueError, match="LLM_MODEL"):
        AgentConfig.from_env()

    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4o")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_API_BASE", "https://proxy.example/v1")

    cfg = AgentConfig.from_env()
    assert cfg.model == "openai/gpt-4o"
    assert cfg.api_key == "sk-test"
    assert cfg.api_base == "https://proxy.example/v1"

    cfg_override = AgentConfig.from_env(model="anthropic/claude-sonnet-4-5")
    assert cfg_override.model == "anthropic/claude-sonnet-4-5"


async def test_llm_client_tool_call_parsing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_raw = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Testing edge cases",
                    reasoning_content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="c_blank",
                            function=SimpleNamespace(name="go_back", arguments="   \n"),
                        ),
                        SimpleNamespace(
                            id="c_bad",
                            function=SimpleNamespace(name="goto", arguments='{"url": "https://a.com'),
                        ),
                        SimpleNamespace(
                            id="c_list",
                            function=SimpleNamespace(name="click", arguments='["e1"]'),
                        ),
                    ],
                )
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            prompt_tokens_details=SimpleNamespace(cached_tokens=7),
        ),
    )

    async def fake_acompletion(**_: Any) -> Any:
        return fake_raw

    monkeypatch.setattr("browser_agent.llm.client.litellm.acompletion", fake_acompletion)
    monkeypatch.setattr("browser_agent.llm.client.litellm.completion_cost", lambda **_: 0.0)

    client = LLMClient(model="deepseek/deepseek-flash")
    resp = await client.complete(messages=[], tools=[])
    assert len(resp.tool_calls) == 3
    assert resp.usage.cached_tokens == 7

    # 1. Whitespace-only arguments -> {}
    tc0 = resp.tool_calls[0]
    assert tc0.id == "c_blank"
    assert tc0.arguments == {}
    assert tc0.raw_arguments == "{}"
    assert tc0.parse_error is None
    validate_tool_call(tc0)

    # 2. Malformed JSON -> explicit parse_error, safe raw_arguments="{}"
    tc1 = resp.tool_calls[1]
    assert tc1.id == "c_bad"
    assert tc1.arguments == {}
    assert tc1.raw_arguments == "{}"
    assert tc1.parse_error is not None
    assert "Malformed JSON arguments" in tc1.parse_error
    with pytest.raises(ValueError, match="Malformed JSON arguments"):
        validate_tool_call(tc1)

    # 3. Non-dict JSON -> explicit parse_error
    tc2 = resp.tool_calls[2]
    assert tc2.id == "c_list"
    assert tc2.arguments == {}
    assert tc2.raw_arguments == "{}"
    assert tc2.parse_error is not None
    assert "JSON object" in tc2.parse_error
    with pytest.raises(ValueError, match="JSON object"):
        validate_tool_call(tc2)

    # 4. Missing tool_call id rejected by ToolCall Pydantic validation
    fake_raw_no_id = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="",
                            function=SimpleNamespace(name="go_back", arguments="{}"),
                        )
                    ],
                )
            )
        ],
        usage=None,
    )

    async def fake_acompletion_no_id(**_: Any) -> Any:
        return fake_raw_no_id

    monkeypatch.setattr("browser_agent.llm.client.litellm.acompletion", fake_acompletion_no_id)
    with pytest.raises(ValidationError):
        await client.complete(messages=[], tools=[])

    # 4. BrowserAgent done branch surfaces parse_error cleanly instead of extra_forbidden
    browser = FakeBrowser(
        observations=[Observation(url="https://a.example", title="A", snapshot="- text")],
        results={},
    )
    llm = FakeLLM(
        responses=[
            LLMResponse(
                content="Bad done json",
                tool_calls=[
                    ToolCall(
                        id="c_bad",
                        name="done",
                        arguments={},
                        raw_arguments="{}",
                        parse_error="Malformed JSON arguments: bad json",
                    )
                ],
            ),
            LLMResponse(
                content="Fixed done",
                tool_calls=[
                    ToolCall(id="c_ok", name="done", arguments={"answer": "OK"})
                ],
            ),
        ]
    )
    agent = BrowserAgent(browser=browser, llm=llm, max_steps=3, runs_dir=tmp_path)
    summary = await agent.run("Test done parse error recovery")
    assert summary.status == "completed"
    assert summary.steps == 2
    tool_msgs = [m for m in llm.seen_messages[1] if m["role"] == "tool"]
    assert "Malformed JSON arguments" in tool_msgs[0]["content"]


async def test_start_url_failure_does_not_spoof_url_for_circuit_breaker(
    tmp_path: Path,
) -> None:
    browser = FakeBrowser(
        observations=[],
        results={
            "init_goto": ToolResult(
                tool_call_id="init_goto",
                name="goto",
                ok=False,
                content="Navigation timeout",
            ),
            "c1": ToolResult(
                tool_call_id="c1",
                name="goto",
                ok=True,
                content="OK | url=https://target.example | title=Target",
                url_after="https://target.example",
            ),
        },
    )
    llm = FakeLLM(
        responses=[
            LLMResponse(
                content="Retry navigation and click.",
                tool_calls=[
                    ToolCall(id="c1", name="goto", arguments={"url": "https://target.example"}),
                    ToolCall(id="c2", name="click", arguments={"ref": "e1"}),
                ],
            ),
            LLMResponse(
                content="Done.",
                tool_calls=[
                    ToolCall(id="c3", name="done", arguments={"answer": "OK"})
                ],
            ),
        ]
    )

    agent = BrowserAgent(browser=browser, llm=llm, max_steps=3, runs_dir=tmp_path)
    summary = await agent.run("Open target", start_url="https://target.example")

    assert summary.status == "completed"
    # c2 must be skipped because navigating from "" to https://target.example trips the circuit breaker
    assert browser.executed == ["init_goto", "c1"]
    assert "URL: (blank)" in llm.seen_messages[0][1]["content"]
    assert "Initial navigation to https://target.example failed" in llm.seen_messages[0][1]["content"]


async def test_mcp_backend_execute_truncates_long_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = PlaywrightMCPBackend()

    async def fake_call_mcp(name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        assert name == "browser_click"
        assert arguments == {"target": "e1"}
        return False, "E" * 5000

    monkeypatch.setattr(backend, "_call_mcp", fake_call_mcp)
    res = await backend.execute(ToolCall(id="c1", name="click", arguments={"ref": "e1"}))
    assert res.ok is False
    assert "Error truncated" in res.content
    assert len(res.content) < 2000


async def test_context_switch_tools_always_trip_circuit_breaker(tmp_path: Path) -> None:
    same_url = "https://same.example"
    browser = FakeBrowser(
        observations=[Observation(url=same_url, title="Tab 0", snapshot='- link "A" [ref=e1]')],
        results={
            "c1": ToolResult(
                tool_call_id="c1",
                name="switch_tab",
                ok=True,
                content=f"OK | url={same_url} | title=Tab 1",
                url_after=same_url,
            ),
        },
    )
    llm = FakeLLM(
        responses=[
            LLMResponse(
                content="Switch tab and click.",
                tool_calls=[
                    ToolCall(id="c1", name="switch_tab", arguments={"tab_index": 1}),
                    ToolCall(id="c2", name="click", arguments={"ref": "e1"}),
                ],
            ),
            LLMResponse(
                content="Done.",
                tool_calls=[
                    ToolCall(id="c3", name="done", arguments={"answer": "OK"})
                ],
            ),
        ]
    )

    agent = BrowserAgent(browser=browser, llm=llm, max_steps=3, runs_dir=tmp_path)
    summary = await agent.run("Switch to second tab")

    assert summary.status == "completed"
    assert browser.executed == ["c1"]
    tool_msgs = [m for m in llm.seen_messages[1] if m["role"] == "tool"]
    assert "Skipped:" in tool_msgs[1]["content"]


async def test_mcp_backend_exception_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = PlaywrightMCPBackend(tool_timeout=15.0)
    click_call = ToolCall(id="c1", name="click", arguments={"ref": "e1"})

    # 1. Missing 'async with' must raise RuntimeError instead of being swallowed
    with pytest.raises(RuntimeError, match="async with"):
        await backend.observe()
    with pytest.raises(RuntimeError, match="async with"):
        await backend.execute(click_call)

    # 2. Broken pipe / CONNECTION_CLOSED must propagate as fatal errors
    async def raise_broken_pipe(_: str, __: dict[str, Any]) -> tuple[bool, str]:
        raise BrokenPipeError("pipe closed")

    monkeypatch.setattr(backend, "_call_mcp", raise_broken_pipe)
    with pytest.raises(BrokenPipeError):
        await backend.observe()
    with pytest.raises(BrokenPipeError):
        await backend.execute(click_call)

    async def raise_conn_closed(_: str, __: dict[str, Any]) -> tuple[bool, str]:
        raise MCPError(mcp_types.CONNECTION_CLOSED, "Connection closed")

    monkeypatch.setattr(backend, "_call_mcp", raise_conn_closed)
    with pytest.raises(MCPError):
        await backend.execute(click_call)

    # 3. TimeoutError -> recoverable with explicit timeout duration
    async def raise_timeout(_: str, __: dict[str, Any]) -> tuple[bool, str]:
        raise TimeoutError()

    monkeypatch.setattr(backend, "_call_mcp", raise_timeout)
    obs = await backend.observe()
    assert "timed out after 15s" in obs.snapshot
    res = await backend.execute(click_call)
    assert res.ok is False
    assert "timed out after 15s" in res.content

    # 4. Non-closed MCPError -> recoverable error result
    async def raise_mcp_invalid(_: str, __: dict[str, Any]) -> tuple[bool, str]:
        raise MCPError(-32602, "Invalid params")

    monkeypatch.setattr(backend, "_call_mcp", raise_mcp_invalid)
    res_err = await backend.execute(click_call)
    assert res_err.ok is False
    assert "Invalid params" in res_err.content


def test_duplicate_tool_names(monkeypatch: pytest.MonkeyPatch) -> None:
    browser = FakeBrowser([], {})
    tools = get_tools(browser)
    for duplicate in (tools[0], tools[-1]):
        monkeypatch.setattr(browser, "tools", lambda: [*tools[:-1], duplicate])
        with pytest.raises(ValueError, match="Duplicate"):
            get_tools(browser)


async def test_empty_batch_and_browser_rejects_done() -> None:
    browser = PlaywrightMCPBackend()
    batch = await execute_batch(browser, [], current_url="")
    assert (batch.status, batch.results, batch.error) == ("continue", [], None)
    result = await browser.execute(ToolCall(id="d", name="done", arguments={"answer": "x"}))
    assert not result.ok and "Unknown tool" in result.content


@pytest.mark.parametrize("name", ["click", "press_key", "scroll", "go_back", "goto", "switch_tab", "new"])
async def test_observe_before_done_even_on_same_url(name: str) -> None:
    browser = FakeBrowser([], {
        "a": ToolResult(tool_call_id="a", name=name, ok=True, content="OK", url_after="same"),
    })
    calls = [ToolCall(id="a", name=name), ToolCall(id="b", name="done", arguments={"answer": "x"})]
    batch = await execute_batch(browser, calls, current_url="same")
    assert batch.status == "continue" and batch.error is None
    assert [r.tool_call_id for r in batch.results] == ["a", "b"]
    assert batch.results[1].skipped and not batch.results[1].ok


def form_calls() -> list[ToolCall]:
    return [
        ToolCall(id="a", name="type", arguments={"ref": "e1", "text": "hello"}),
        ToolCall(id="b", name="type", arguments={"ref": "e2", "text": "world"}),
    ]


@pytest.mark.parametrize(
    "submit,ok,url,skip",
    [
        (False, True, "same", False),
        ("false", True, "same", False),
        (True, True, "same", True),
        (False, False, "same", True),
        (False, True, "changed", True),
    ],
)
async def test_form_batch(submit: bool | str, ok: bool, url: str, skip: bool) -> None:
    calls = form_calls()
    calls[0].arguments["submit"] = submit
    browser = FakeBrowser([], {
        "a": ToolResult(tool_call_id="a", name="type", ok=ok, content="first", url_after=url),
        "b": ToolResult(tool_call_id="b", name="type", ok=True, content="second"),
    })
    batch = await execute_batch(browser, calls, current_url="same")
    assert batch.status == "continue"
    assert browser.executed == (["a"] if skip else ["a", "b"])
    assert batch.results[1].skipped is skip


@pytest.mark.parametrize("valid", [True, False])
async def test_done_stops_batch(valid: bool) -> None:
    browser = FakeBrowser([], {})
    args = {"answer": "blocked"} if valid else {"extra": 1}
    calls = [ToolCall(id="d", name="done", arguments=args), *form_calls()]
    batch = await execute_batch(browser, calls, current_url="")
    assert batch.status == ("done" if valid else "continue")
    assert batch.answer == ("blocked" if valid else None)
    assert [r.skipped for r in batch.results] == [False, True, True]
    assert batch.results[0].ok is valid
    assert browser.executed == []


async def test_partial_results_survive_fatal_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    browser = FakeBrowser([], {})
    first = ToolResult(tool_call_id="a", name="type", ok=True, content="saved")
    error = BrokenPipeError("MCP disconnected")

    async def execute(call: ToolCall) -> ToolResult:
        if call.id == "a":
            return first
        raise error

    monkeypatch.setattr(browser, "execute", execute)
    calls = form_calls()
    batch = await execute_batch(browser, calls, current_url="")
    assert batch.status == "error" and batch.error is error
    assert batch.results == [first] and error.__traceback__ is not None

    agent = BrowserAgent(browser, FakeLLM([LLMResponse(tool_calls=calls)]), runs_dir=tmp_path)
    summary = await agent.run("Fill form")
    assert summary.status == "failed" and summary.steps == 1
    record = StepRecord.model_validate_json((Path(summary.run_dir) / "trajectory.jsonl").read_text())
    assert record.tool_results == [first]
    assert record.fatal_error == "BrokenPipeError: MCP disconnected"


async def test_history_commit_and_cancellation(tmp_path: Path) -> None:
    run = TraceRun("test", "fake", tmp_path, swallow_errors=True)
    with pytest.raises(asyncio.CancelledError):
        async with run:
            async with run.step(1) as first:
                first.record_llm(LLMResponse(usage=UsageStats(prompt_tokens=5, cost_usd=0.125)))
                assert run.history == []
            async with run.step(2) as second:
                assert run.history == [first.record]
                second.record_llm(LLMResponse(usage=UsageStats(completion_tokens=3, cached_tokens=2)))
                raise asyncio.CancelledError()
    assert run.summary and run.summary.status == "interrupted"
    assert run.summary.steps == 2
    assert run.summary.total_prompt_tokens == 5 and run.summary.total_completion_tokens == 3
    assert run.summary.total_cached_tokens == 2 and run.summary.total_cost_usd == 0.125
    lines = (run.run_dir / "trajectory.jsonl").read_text().splitlines()
    assert [StepRecord.model_validate_json(line) for line in lines] == run.history
    assert run.history[-1].fatal_error.startswith("CancelledError")


@pytest.mark.parametrize("finish", [True, False])
async def test_skipped_done_and_last_step(tmp_path: Path, finish: bool) -> None:
    browser = FakeBrowser([], {
        "a": ToolResult(tool_call_id="a", name="click", ok=True, content="clicked", url_after="https://example.com"),
    })
    early = ToolCall(id="b", name="done", arguments={"answer": "too soon"})
    final = ToolCall(id="c", name="done", arguments={"answer": "blocked"})
    llm = FakeLLM([
        LLMResponse(tool_calls=[ToolCall(id="a", name="click"), early]),
        LLMResponse(tool_calls=[final] if finish else []),
    ])
    seen = []
    summary = await BrowserAgent(browser, llm, max_steps=2, runs_dir=tmp_path, on_step=seen.append).run("test")
    assert len(seen) == summary.steps == 2
    assert seen[0].tool_results[1].skipped
    assert summary.status == ("completed" if finish else "max_steps")
    assert "success" not in json.loads((Path(summary.run_dir) / "summary.json").read_text())
    assert summary.final_answer == ("blocked" if finish else None)


async def test_callback_cannot_rewrite_committed_history(tmp_path: Path) -> None:
    def edit_step(step: StepRecord) -> None:
        step.tool_calls[0].arguments.clear()
        step.usage.prompt_tokens = 0

    done = ToolCall(id="d", name="done", arguments={"answer": "original"})
    llm = FakeLLM([LLMResponse(tool_calls=[done], usage=UsageStats(prompt_tokens=7))])
    agent = BrowserAgent(FakeBrowser([], {}), llm, runs_dir=tmp_path, on_step=edit_step)
    summary = await agent.run("test")
    assert summary.final_answer == "original"
    assert summary.total_prompt_tokens == 7


async def test_legacy_done_readable_only_in_history() -> None:
    call = ToolCall(id="d", name="done", arguments={"answer": "blocked", "success": False})
    result = ToolResult(tool_call_id="d", name="done", ok=True, content="OK")
    record = StepRecord(step=1, tool_calls=[call], tool_results=[result])
    restored = StepRecord.model_validate_json(record.model_dump_json())
    assert restored.tool_calls[0].arguments == call.arguments
    batch = await execute_batch(FakeBrowser([], {}), [call], current_url="")
    assert batch.status == "continue" and not batch.results[0].ok


@pytest.mark.parametrize("status,code", [
    ("completed", 0), ("failed", 1), ("max_steps", 1), ("interrupted", 130),
])
async def test_cli_exit_status(status, code, monkeypatch, capsys) -> None:
    args = SimpleNamespace(model="fake", max_steps=1, headless=True, task="test", url=None)
    monkeypatch.setattr(cli, "PlaywrightMCPBackend", lambda **kwargs: FakeBrowser([], {}))

    async def run(self, task, start_url):
        return RunSummary(
            run_id="test", task=task, model="fake", status=status,
            final_answer="Login required" if status == "completed" else None,
        )

    monkeypatch.setattr(BrowserAgent, "run", run)
    assert await cli._run_cli(args) == code
    output = capsys.readouterr().out
    assert status in output and "success" not in output


async def test_explicit_run_completion(tmp_path: Path) -> None:
    async with TraceRun("test", "fake", tmp_path) as run:
        run.mark_done("answer")
        assert run.status == "completed"
    assert run.summary and run.summary.final_answer == "answer"


async def test_empty_answer_still_completes(tmp_path: Path) -> None:
    done = ToolCall(id="d", name="done", arguments={"answer": ""})
    llm = FakeLLM([LLMResponse(tool_calls=[done])])
    summary = await BrowserAgent(FakeBrowser([], {}), llm, runs_dir=tmp_path).run("test")
    assert summary.status == "completed" and summary.final_answer == ""
