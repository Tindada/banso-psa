from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_core import Agent, Executor, TraceSession
from agent_core.config import AgentConfig
from agent_core.models import LLMResponse, StepRecord, ToolCall, ToolResult
from agent_core.trace import read_events

from .fakes import FakeProvider, FakeLLM


@pytest.mark.parametrize("content", ["OK", "", None])
async def test_tool_free_reply_finishes_and_preserves_original_content(tmp_path, content):
    llm = FakeLLM([LLMResponse(content=content)])
    session = TraceSession.create(tmp_path)
    result = await Agent(Executor([]), llm, max_steps=1).run("Reply", session)
    assert result.status == "completed" and result.final_answer == (content or "")
    (record,) = (event for event in session.history if isinstance(event, StepRecord))
    assert record.assistant_content == content
    assert record.tool_calls == record.tool_results == ()


async def test_failed_run_records_error(tmp_path: Path) -> None:
    llm = FakeLLM(responses=[RuntimeError("API key invalid")])

    agent = Agent(executor=Executor([]), llm=llm, max_steps=5)
    session = TraceSession.create(tmp_path)
    result = await agent.run("Test failure handling", session)

    assert result.status == "failed"
    assert result.error and result.error.count("RuntimeError: API key invalid") == 1

    step, end = read_events(session.path)[-2:]
    assert "API key invalid" in step.fatal_error
    assert end == result


def test_rejects_zero_max_steps():
    with pytest.raises(ValueError, match="max_steps"):
        Agent(Executor([]), FakeLLM([]), max_steps=0)


async def test_on_step_error_isolation(tmp_path, capsys):
    llm = FakeLLM([LLMResponse(content="OK")])

    def broken_callback(_: StepRecord) -> None:
        raise RuntimeError("UI print failed")

    agent = Agent(
        executor=Executor([]),
        llm=llm,
        max_steps=5,
        on_step=broken_callback,
    )
    session = TraceSession.create(tmp_path)
    result = await agent.run("Test callback isolation", session)
    assert "UI print failed" in capsys.readouterr().err
    assert result.status == "completed"
    assert result.final_answer == "OK"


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
    agent = Agent(Executor([]), llm, max_steps=2)
    session = TraceSession.create(tmp_path)
    result = await agent.run("Test tool parse error recovery", session)
    assert result.status == "completed"
    tool_msgs = [m for m in llm.seen_messages[1] if m["role"] == "tool"]
    assert "Malformed JSON arguments" in tool_msgs[0]["content"]


async def test_partial_results_persist_on_disconnect(tmp_path: Path) -> None:
    first = ToolResult(tool_call_id="a", name="echo", ok=True, content="saved")
    provider = FakeProvider({"a": first, "b": BrokenPipeError("provider disconnected")})
    calls = [
        ToolCall(id="a", name="echo", arguments={"text": "hello"}),
        ToolCall(id="b", name="echo", arguments={"text": "bye"}),
    ]
    agent = Agent(Executor([provider]), FakeLLM([LLMResponse(tool_calls=calls)]))
    session = TraceSession.create(tmp_path)
    result = await agent.run("Echo text", session)
    assert result.status == "failed"
    record = read_events(session.path)[2]
    messages = agent.context_builder.build(session.history)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert record.tool_results == (first,)
    assert record.fatal_error == "BrokenPipeError: provider disconnected"


async def test_callback_receives_committed_record(tmp_path: Path) -> None:
    session = TraceSession.create(tmp_path)
    seen = []

    def observe(step: StepRecord) -> None:
        seen.append((step, session.history[-1]))

    llm = FakeLLM([LLMResponse(content="finished")])
    await Agent(Executor([]), llm, on_step=observe).run("test", session)
    [(step, committed)] = seen
    assert step is committed


async def test_echo_round_trip_replays_tool_result(tmp_path):
    llm = FakeLLM([
        LLMResponse(tool_calls=[ToolCall(id="a", name="echo", arguments={"text": "hello"})]),
        LLMResponse(content="OK"),
    ])
    session = TraceSession.create(tmp_path)
    result = await Agent(Executor([FakeProvider()]), llm).run("Repeat hello", session)
    assert result.status == "completed"
    messages = llm.seen_messages[1]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[1]["content"] == "Task: Repeat hello"
    call = messages[2]["tool_calls"][0]
    assert call["id"] == "a"
    assert json.loads(call["function"]["arguments"]) == {"text": "hello"}
    assert messages[-1] == {"role": "tool", "tool_call_id": "a", "content": "hello"}


async def test_continue_after_max_steps(tmp_path):
    def echo(text):
        return LLMResponse(tool_calls=[ToolCall(id=text, name="echo", arguments={"text": text})])

    llm = FakeLLM([
        LLMResponse(content="ready"),
        echo("a"), echo("b"),
        echo("c"), LLMResponse(content="done"),
    ])
    provider = FakeProvider()
    steps = []
    agent = Agent(Executor([provider]), llm, max_steps=2, on_step=steps.append)
    session = TraceSession.create(tmp_path)

    first = await agent.run("start", session)
    limited = await agent.run("collect", session)
    resumed = await agent.run("continue", session)

    assert [first.status, limited.status, resumed.status] == ["completed", "max_steps", "completed"]
    assert limited.final_answer is None and resumed.final_answer == "done"
    assert provider.executed == ["a", "b", "c"]
    assert [(s.run_id, s.step) for s in steps] == [
        (first.run_id, 1), (limited.run_id, 1), (limited.run_id, 2),
        (resumed.run_id, 1), (resumed.run_id, 2),
    ]

    # The first request of the third turn includes both completed tool exchanges.
    messages = llm.seen_messages[-2]
    assert [m["content"] for m in messages if m["role"] == "user"] == [
        "Task: start", "Task: collect", "Task: continue",
    ]
    assert messages[2]["content"] == "ready"
    assert [m["tool_calls"][0]["id"] for m in messages if "tool_calls" in m] == ["a", "b"]
    assert [(m["tool_call_id"], m["content"]) for m in messages if m["role"] == "tool"] == [
        ("a", "a"), ("b", "b"),
    ]
