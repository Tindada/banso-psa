from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_core.executor import Executor
from agent_core.config import AgentConfig
from agent_core.agent import Agent
from agent_core.models import LLMResponse, StepRecord, ToolCall, ToolResult, UsageStats

from .fakes import FakeProvider, FakeLLM


async def test_first_tool_free_reply_finishes(tmp_path):
    llm = FakeLLM([LLMResponse(content="OK", usage=UsageStats(completion_tokens=7))])
    seen = []
    agent = Agent(Executor([]), llm, max_steps=1, runs_dir=tmp_path, on_step=seen.append)
    summary = await agent.run("Reply")
    assert summary.status == "completed" and summary.steps == 1
    assert summary.final_answer == "OK"
    assert summary.total_completion_tokens == 7
    record = StepRecord.model_validate_json((Path(summary.run_dir) / "trajectory.jsonl").read_text())
    assert seen == [record]
    assert record.assistant_content == "OK"
    assert record.tool_calls == record.tool_results == []


@pytest.mark.parametrize("content", ["", None])
async def test_empty_reply_preserves_original_content(tmp_path, content):
    llm = FakeLLM([LLMResponse(content=content)])
    summary = await Agent(Executor([]), llm, max_steps=1, runs_dir=tmp_path).run("Reply")
    assert summary.status == "completed" and summary.final_answer == ""
    record = StepRecord.model_validate_json((Path(summary.run_dir) / "trajectory.jsonl").read_text())
    assert record.assistant_content == content


async def test_fatal_error_persisted_by_trace_context_managers(tmp_path: Path) -> None:
    llm = FakeLLM(responses=[RuntimeError("API key invalid")])

    agent = Agent(executor=Executor([]), llm=llm, max_steps=5, runs_dir=tmp_path)
    summary = await agent.run("Test failure handling")

    assert summary.status == "failed"
    assert summary.error and summary.error.count("RuntimeError: API key invalid") == 1
    assert summary.steps == 1

    run_dir = Path(summary.run_dir)
    step_json = json.loads((run_dir / "trajectory.jsonl").read_text(encoding="utf-8").strip())
    assert "API key invalid" in step_json["fatal_error"]
    summary_json = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_json["status"] == "failed"


def test_rejects_zero_max_steps(tmp_path):
    with pytest.raises(ValueError, match="max_steps"):
        Agent(Executor([]), FakeLLM([]), max_steps=0, runs_dir=tmp_path)


async def test_on_step_error_isolation(tmp_path, capsys):
    llm = FakeLLM([LLMResponse(content="OK")])

    def broken_callback(_: StepRecord) -> None:
        raise RuntimeError("UI print failed")

    agent = Agent(
        executor=Executor([]),
        llm=llm,
        max_steps=5,
        runs_dir=tmp_path,
        on_step=broken_callback,
    )
    summary = await agent.run("Test callback isolation")
    assert "UI print failed" in capsys.readouterr().err
    assert summary.status == "completed"
    assert summary.final_answer == "OK"


def test_agent_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agent_core.config.load_dotenv", lambda: None)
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


async def test_agent_recovers_from_invalid_tool_json(tmp_path: Path) -> None:
    bad = ToolCall(id="bad", name="echo", parse_error="Malformed JSON arguments: bad json")
    llm = FakeLLM([LLMResponse(tool_calls=[bad]), LLMResponse(content="OK")])
    agent = Agent(Executor([]), llm, max_steps=2, runs_dir=tmp_path)
    summary = await agent.run("Test tool parse error recovery")
    assert summary.status == "completed"
    assert summary.steps == 2
    tool_msgs = [m for m in llm.seen_messages[1] if m["role"] == "tool"]
    assert "Malformed JSON arguments" in tool_msgs[0]["content"]


async def test_partial_results_persist_on_disconnect(tmp_path: Path) -> None:
    first = ToolResult(tool_call_id="a", name="echo", ok=True, content="saved")
    provider = FakeProvider({"a": first, "b": BrokenPipeError("provider disconnected")})
    calls = [
        ToolCall(id="a", name="echo", arguments={"text": "hello"}),
        ToolCall(id="b", name="echo", arguments={"text": "bye"}),
    ]
    agent = Agent(Executor([provider]), FakeLLM([LLMResponse(tool_calls=calls)]), runs_dir=tmp_path)
    summary = await agent.run("Echo text")
    assert summary.status == "failed" and summary.steps == 1
    record = StepRecord.model_validate_json((Path(summary.run_dir) / "trajectory.jsonl").read_text())
    assert record.tool_results == [first]
    assert record.fatal_error == "BrokenPipeError: provider disconnected"


@pytest.mark.parametrize("finish", [True, False])
async def test_last_step_with_or_without_tools(tmp_path: Path, finish: bool) -> None:
    provider = FakeProvider()
    llm = FakeLLM([
        LLMResponse(content="Checking", tool_calls=[ToolCall(id="a", name="echo")]),
        LLMResponse(content="Final") if finish else LLMResponse(tool_calls=[ToolCall(id="b", name="echo")]),
    ])
    seen = []
    agent = Agent(Executor([provider]), llm, max_steps=2, runs_dir=tmp_path, on_step=seen.append)
    summary = await agent.run("test")
    assert len(seen) == summary.steps == 2
    assert provider.executed == (["a"] if finish else ["a", "b"])
    assert summary.status == ("completed" if finish else "max_steps")
    assert summary.final_answer == ("Final" if finish else None)


async def test_callback_cannot_rewrite_committed_history(tmp_path: Path) -> None:
    edited = []

    def edit_step(step: StepRecord) -> None:
        if step.step == 1:
            step.tool_calls[0].arguments.clear()
            step.usage.prompt_tokens = 0
            edited.append(step.step)

    provider = FakeProvider({
        "a": ToolResult(tool_call_id="a", name="echo", ok=True, content="hello"),
    })
    echo = ToolCall(id="a", name="echo", arguments={"text": "hello"})
    llm = FakeLLM([
        LLMResponse(tool_calls=[echo], usage=UsageStats(prompt_tokens=7)),
        LLMResponse(content="finished"),
    ])
    agent = Agent(Executor([provider]), llm, runs_dir=tmp_path, on_step=edit_step)
    summary = await agent.run("test")

    assert edited == [1]
    prior = next(m for m in llm.seen_messages[1] if m["role"] == "assistant")
    assert json.loads(prior["tool_calls"][0]["function"]["arguments"]) == {"text": "hello"}
    assert summary.total_prompt_tokens == 7


async def test_echo_round_trip_replays_tool_result(tmp_path):
    llm = FakeLLM([
        LLMResponse(tool_calls=[ToolCall(id="a", name="echo", arguments={"text": "hello"})]),
        LLMResponse(content="OK"),
    ])
    summary = await Agent(Executor([FakeProvider()]), llm, runs_dir=tmp_path).run("Repeat hello")
    assert summary.status == "completed" and summary.steps == 2
    messages = llm.seen_messages[1]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[1]["content"] == "Task: Repeat hello"
    assert messages[2]["tool_calls"][0]["id"] == "a"
    assert messages[-1] == {"role": "tool", "tool_call_id": "a", "content": "hello"}
