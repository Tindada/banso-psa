import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from banso_psa.core import Agent, Executor, TraceSession
from banso_psa.core.models import LLMResponse, RunStarted, ToolCall, ToolResult, UserMessage
from banso_psa.core.trace import TraceWriteError, read_events

from .fakes import FakeLLM, FakeProvider


def test_metadata(tmp_path):
    trace = TraceSession.create(tmp_path)
    directory = trace.session_dir
    assert TraceSession.read_metadata(directory) == {}
    trace.update_metadata(title="你好")
    trace.update_metadata(pinned=True)
    assert TraceSession.read_metadata(directory) == {"title": "你好", "pinned": True}
    (directory / "metadata.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        TraceSession.read_metadata(directory)


async def test_step_latency_in_milliseconds(tmp_path, monkeypatch):
    now = 10.0
    monkeypatch.setattr("banso_psa.core.trace.recorder.time", SimpleNamespace(perf_counter=lambda: now))
    session = TraceSession.create(tmp_path)
    async with session.step("run", 1):
        now += 0.125
    assert session.history[0].latency_ms == 125


@pytest.mark.parametrize("interrupt", [asyncio.CancelledError, KeyboardInterrupt])
async def test_history_commit_and_cancellation(tmp_path, interrupt):
    session = TraceSession.create(tmp_path)
    provider = FakeProvider({"b": interrupt()})
    llm = FakeLLM([
        LLMResponse(tool_calls=[ToolCall(id="a", name="echo")]),
        LLMResponse(
            tool_calls=[ToolCall(id="done", name="echo"), ToolCall(id="b", name="echo")],
        ),
    ])
    with pytest.raises(interrupt):
        await Agent(Executor([provider]), llm).run("task", session)
    events = read_events(session.path)
    assert events == session.history
    assert [r.tool_call_id for r in events[-2].tool_results] == ["done"]
    assert events[-2].fatal_error.startswith(interrupt.__name__)
    assert events[-1].status == "interrupted"
    assert TraceSession.load(session.session_dir).history == events


async def test_write_failure_stops_session(tmp_path):
    session = TraceSession.create(tmp_path)
    session.path.mkdir()
    agent = Agent(Executor([]), FakeLLM([]))
    with pytest.raises(TraceWriteError):
        await agent.run("fail", session)
    with pytest.raises(TraceWriteError, match="Cannot extend"):
        await agent.run("again", session)
    assert session.history == ()


async def test_step_snapshots_once_and_shares_committed_record(tmp_path):
    session = TraceSession.create(tmp_path)
    call = ToolCall(id="a", name="test", arguments={"items": [1]})
    result = ToolResult(tool_call_id="a", name="test", ok=True, content="ok", meta={"items": [2]})
    async with session.step("run", 1) as step:
        step.record_llm(LLMResponse(tool_calls=[call]))
        step.record_tool_result(result)
        assert step.record is None and session.history == ()

    call.arguments["items"].clear()
    result.meta["items"].clear()
    record = step.record
    assert record is not None
    assert session.history[0] is record
    assert record.tool_calls[0].arguments == {"items": [1]}
    assert record.tool_results[0].meta == {"items": [2]}
    assert read_events(session.path) == session.history


async def test_committed_fields_are_frozen(tmp_path):
    session = TraceSession.create(tmp_path)
    async with session.step("run", 1) as step:
        step.record_llm(LLMResponse(tool_calls=[ToolCall(id="a", name="test")]))
        step.record_tool_result(ToolResult(tool_call_id="a", name="test", ok=True, content="ok"))
    record = step.record
    assert record is not None
    assert isinstance(record.tool_calls, tuple) and isinstance(record.tool_results, tuple)
    for obj, field, value in (
        (record, "step", 2),
        (record.usage, "prompt_tokens", 42),
        (record.tool_calls[0], "name", "other"),
        (record.tool_results[0], "content", "changed"),
    ):
        with pytest.raises(ValidationError, match="frozen_instance"):
            setattr(obj, field, value)


async def test_session_serializes_runs(tmp_path):
    entered = asyncio.Event()
    release = asyncio.Event()

    class BlockingLLM(FakeLLM):
        async def complete(self, messages, tools):
            entered.set()
            await release.wait()
            return await super().complete(messages, tools)

    session = TraceSession.create(tmp_path)
    agent = Agent(Executor([]), BlockingLLM([LLMResponse(content="a"), LLMResponse(content="b")]))
    first = asyncio.create_task(agent.run("one", session))
    await asyncio.wait_for(entered.wait(), timeout=2)
    second = asyncio.create_task(agent.run("two", session))
    await asyncio.sleep(0)
    release.set()
    a, b = await asyncio.gather(first, second)
    assert [e.run_id for e in session.history] == [a.run_id] * 4 + [b.run_id] * 4


async def test_failed_run_can_be_followed_by_another(tmp_path):
    session = TraceSession.create(tmp_path)
    llm = FakeLLM([RuntimeError("no response"), LLMResponse(content="ok")])
    agent = Agent(Executor([]), llm)
    assert (await agent.run("one", session)).status == "failed"
    assert (await agent.run("two", session)).status == "completed"
    assert [m["role"] for m in llm.seen_messages[1]] == ["system", "user", "user"]


async def test_session_log_replays_two_turns(tmp_path):
    session = TraceSession.create(tmp_path)
    llm = FakeLLM([LLMResponse(content="A"), LLMResponse(content="B")])
    agent = Agent(Executor([]), llm)
    first = await agent.run("one", session)
    second = await agent.run("two", session)

    assert list(session.session_dir.iterdir()) == [session.path]
    events = read_events(session.path)
    assert events == session.history
    assert [e.type for e in events] == ["user", "run_started", "step", "run_finished"] * 2
    assert (events[3], events[7]) == (first, second)
    assert agent.context_builder.build(events[:-2]) == llm.seen_messages[1]


def test_load_rejects_missing_trailing_newline(tmp_path):
    session = TraceSession.create(tmp_path)
    session.append(UserMessage(run_id="one", content="hello"))
    data = session.path.read_bytes()[:-1]
    session.path.write_bytes(data)
    with pytest.raises(ValueError, match="Missing trailing newline"):
        TraceSession.load(session.session_dir)
    assert session.path.read_bytes() == data


async def test_load_skips_unfinished_run_and_appends_in_place(tmp_path):
    original = TraceSession.create(tmp_path)
    llm = FakeLLM([LLMResponse(content="A"), LLMResponse(content="C")])
    agent = Agent(Executor([]), llm)
    first = await agent.run("one", original)
    complete = original.history
    original.append(UserMessage(run_id="unfinished", content="two"))
    original.append(RunStarted(run_id="unfinished", model="fake"))
    async with original.step("unfinished", 1) as step:
        step.record_llm(LLMResponse(content="partial"))
    before = original.path.read_bytes()

    loaded = TraceSession.load(str(original.session_dir))
    assert loaded.session_id == original.session_id
    assert loaded.path == original.path
    assert loaded.history == complete
    assert loaded.path.read_bytes() == before

    last = await agent.run("three", loaded)
    assert last.run_id != first.run_id
    assert [m["content"] for m in llm.seen_messages[-1][1:]] == ["one", "A", "three"]
    assert loaded.path.read_bytes().startswith(before)
    assert TraceSession.load(loaded.session_dir).history == loaded.history


async def test_load_empty_missing_and_corrupt_logs(tmp_path):
    path = tmp_path / "events.jsonl"
    with pytest.raises(FileNotFoundError):
        TraceSession.load(tmp_path)
    assert not path.exists()
    path.touch()
    session = TraceSession.load(tmp_path)
    assert session.history == ()
    await Agent(Executor([]), FakeLLM([RuntimeError("failed")])).run("one", session)
    assert TraceSession.load(tmp_path).history == session.history
    damaged = path.read_bytes() + b'{"type":"user"'
    path.write_bytes(damaged)
    with pytest.raises(ValidationError):
        TraceSession.load(tmp_path)
    assert path.read_bytes() == damaged
