from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from browser_agent import cli
from browser_agent.config import AgentConfig
from browser_agent.context.builder import SimpleContextBuilder
from browser_agent.core.agent import BrowserAgent
from browser_agent.models import LLMResponse, Observation, RunSummary, StepRecord, ToolCall, ToolResult, UsageStats

from .fakes import FakeBrowser, FakeLLM


def done_response() -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(id="done", name="done", arguments={"answer": "OK"})])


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
    llm = FakeLLM([done_response()])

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


async def test_agent_recovers_from_invalid_done_json(tmp_path: Path) -> None:
    bad = ToolCall(id="bad", name="done", parse_error="Malformed JSON arguments: bad json")
    llm = FakeLLM([LLMResponse(tool_calls=[bad]), done_response()])
    agent = BrowserAgent(FakeBrowser([], {}), llm, max_steps=2, runs_dir=tmp_path)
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
            done_response(),
        ]
    )

    agent = BrowserAgent(browser=browser, llm=llm, max_steps=3, runs_dir=tmp_path)
    summary = await agent.run("Open target", start_url="https://target.example")

    assert summary.status == "completed"
    assert browser.executed == ["init_goto", "c1"]
    assert "URL: (blank)" in llm.seen_messages[0][1]["content"]
    assert "Initial navigation to https://target.example failed" in llm.seen_messages[0][1]["content"]


async def test_switch_tab_skips_click_on_same_url(tmp_path: Path) -> None:
    url = "https://same.example"
    switched = ToolResult(tool_call_id="a", name="switch_tab", ok=True, content="OK", url_after=url)
    browser = FakeBrowser([Observation(url=url)], {"a": switched})
    calls = [
        ToolCall(id="a", name="switch_tab", arguments={"tab_index": 1}),
        ToolCall(id="b", name="click", arguments={"ref": "e1"}),
    ]
    llm = FakeLLM([LLMResponse(tool_calls=calls), done_response()])
    summary = await BrowserAgent(browser, llm, runs_dir=tmp_path).run("Switch tabs")

    assert summary.status == "completed"
    assert browser.executed == ["a"]
    tool_msgs = [m for m in llm.seen_messages[1] if m["role"] == "tool"]
    assert "Skipped:" in tool_msgs[1]["content"]


async def test_partial_results_persist_on_disconnect(tmp_path: Path) -> None:
    first = ToolResult(tool_call_id="a", name="type", ok=True, content="saved")
    browser = FakeBrowser([], {"a": first, "b": BrokenPipeError("MCP disconnected")})
    calls = [
        ToolCall(id="a", name="type", arguments={"ref": "e1", "text": "hello"}),
        ToolCall(id="b", name="click", arguments={"ref": "e2"}),
    ]
    agent = BrowserAgent(browser, FakeLLM([LLMResponse(tool_calls=calls)]), runs_dir=tmp_path)
    summary = await agent.run("Fill form")
    assert summary.status == "failed" and summary.steps == 1
    record = StepRecord.model_validate_json((Path(summary.run_dir) / "trajectory.jsonl").read_text())
    assert record.tool_results == [first]
    assert record.fatal_error == "BrokenPipeError: MCP disconnected"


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
    edited = []

    def edit_step(step: StepRecord) -> None:
        if step.step == 1:
            step.tool_calls[0].arguments.clear()
            step.usage.prompt_tokens = 0
            edited.append(step.step)

    browser = FakeBrowser([], {
        "a": ToolResult(tool_call_id="a", name="click", ok=True, content="clicked"),
    })
    click = ToolCall(id="a", name="click", arguments={"ref": "e1"})
    done = ToolCall(id="b", name="done", arguments={"answer": "finished"})
    llm = FakeLLM([
        LLMResponse(tool_calls=[click], usage=UsageStats(prompt_tokens=7)),
        LLMResponse(tool_calls=[done]),
    ])
    agent = BrowserAgent(browser, llm, runs_dir=tmp_path, on_step=edit_step)
    summary = await agent.run("test")

    assert edited == [1]
    prior = next(m for m in llm.seen_messages[1] if m["role"] == "assistant")
    assert json.loads(prior["tool_calls"][0]["function"]["arguments"]) == {"ref": "e1"}
    assert summary.total_prompt_tokens == 7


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
