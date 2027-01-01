import asyncio
import json
import threading
from contextlib import asynccontextmanager

import pytest

from banso_psa.app.web import sessions
from banso_psa.app.web.events import stream_events
from banso_psa.core.agent import Agent
from banso_psa.core.executor import Executor
from banso_psa.core.models import LLMResponse, RunFinished, RunStarted, StepRecord, ToolCall, ToolResult, UserMessage
from banso_psa.core.trace import TraceWriteError
from tests.fakes import FakeLLM, FakeProvider
from tests.web_client import FAKE_CONFIG, web_client


async def fake_config():
    return FAKE_CONFIG


@pytest.fixture
def closed_agents(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    closed = []

    @asynccontextmanager
    async def fake_search(config):
        model = FakeLLM([LLMResponse(content="first"), LLMResponse(content="second")])
        agent = Agent(Executor([]), model, resume_notice="reset")
        try:
            yield agent
        finally:
            closed.append(agent)

    monkeypatch.setattr(sessions, "open_search_agent", fake_search)
    return closed


async def run(manager, key, message):
    _, _, task = await manager.start(key, message)
    return await task


async def test_independent_conversations_and_cleanup(closed_agents):
    manager = sessions.SessionManager(fake_config)
    a = await manager.create()
    b = await manager.create()
    assert manager.list_sessions() == [b, a]

    first, second = manager.get(a), manager.get(b)
    assert (await run(manager, a, "hello")).final_answer == "first"
    assert not second.trace.history
    assert (await run(manager, a, "again")).final_answer == "second"
    assert first.agent.llm.seen_messages[1][1]["content"] == "hello"

    await manager.close(a)
    assert closed_agents == [first.agent]
    with pytest.raises(KeyError):
        manager.get(a)
    assert (await run(manager, b, "other")).final_answer == "first"
    await manager.close_all()
    assert closed_agents == [first.agent, second.agent]
    assert set(manager.list_sessions()) == {a, b}


async def test_idle_session_cleanup(closed_agents):
    manager = sessions.SessionManager(fake_config)
    key = await manager.create()
    await run(manager, key, "hello")
    session = manager.get(key)
    session.idle_since -= 1800
    await manager.snapshot(key)
    await manager.close_idle(1800)
    assert closed_agents == [session.agent]
    assert (await manager.snapshot(key)).history == session.trace.history
    await run(manager, key, "continue")
    assert manager.get(key).agent is not session.agent
    await manager.close_all()


async def test_running_session_not_closed(closed_agents, monkeypatch):
    manager = sessions.SessionManager(fake_config)
    key = await manager.create()
    session = manager.get(key)

    async def complete(messages, tools):
        session.idle_since -= 1800
        await manager.close_idle(1800)
        return LLMResponse(content="done")

    monkeypatch.setattr(session.agent.llm, "complete", complete)
    result = await run(manager, key, "hello")
    assert result.final_answer == "done"
    await manager.close_idle(1800)
    assert not closed_agents
    await manager.close_all()


async def test_missing_config_allows_history_but_prevents_opening(closed_agents):
    manager = sessions.SessionManager(fake_config)
    key = await manager.create()
    await run(manager, key, "hello")
    await manager.close_all()

    async with web_client(config=None) as (client, _, _):
        url = f"/sessions/{key}"
        assert (await client.get(url)).json()["messages"]
        assert (await client.post("/sessions")).status_code == 503
        assert (await client.post(f"{url}/chat", json={"content": "again"})).status_code == 503


async def test_config_applies_on_agent_open(closed_agents, monkeypatch):
    opened = []
    fake_search = sessions.open_search_agent

    def record_open(config):
        assert config.search == config.fetch
        assert config.search.provider == "deepseek" and config.search.api_base is None
        assert config.search.api_key == "first-key"
        opened.append(config.llm.model)
        return fake_search(config)

    monkeypatch.setattr(sessions, "open_search_agent", record_open)
    async with web_client(config=None) as (client, manager, _):
        initial = {"model": "deepseek/first", "api_base": None, "api_key": "first-key"}
        assert (await client.put("/settings", json=initial)).status_code == 200
        key = await manager.create()
        update = {"model": "deepseek/second", "api_base": None}
        assert (await client.put("/settings", json=update)).status_code == 200
        await run(manager, key, "still first")
        await manager.create()
        await manager.close(key)
        await run(manager, key, "reopen")
        assert opened == ["deepseek/first", "deepseek/second", "deepseek/second"]


async def test_session_routes(closed_agents):
    async with web_client() as (client, manager, _):
        assert (await client.get("/sessions")).json() == []
        key = (await client.post("/sessions")).json()["session_id"]
        url = f"/sessions/{key}"
        assert (await client.get(url)).json()["messages"] == []
        body = {"content": "a" * 31 + "🌍 extra"}
        delete_url = f"{url}?confirm=true"
        async with manager.get(key).trace.run_lock:
            snapshot = (await client.get(url)).json()
            assert snapshot["state"] == "busy"
            assert (await client.post(f"{url}/chat", json=body)).status_code == 409
            assert (await client.delete(delete_url)).status_code == 409
        response = await client.post(f"{url}/chat", json=body)
        assert response.status_code == 202 and response.json() == {"cursor": 0, "title": "a" * 31 + "🌍"}
        stream = await client.get(f"{url}/events?after=0")
        assert stream.headers["content-type"].startswith("text/event-stream")
        assert "event: run_started" in stream.text
        assert '"final_answer": "first"' in stream.text
        assert "event: step" not in stream.text
        assert "event: reset" in (await client.get(f"{url}/events?after=999")).text
        assert (await client.get(f"{url}/events?after=-1")).status_code == 422
        assert (await client.get("/sessions/missing/events")).status_code == 404
        assert (await client.delete(url)).status_code == 400
        assert (await client.delete(delete_url)).status_code == 204
        assert (await client.get(url)).status_code == 404
        assert (await client.delete(delete_url)).status_code == 404
        assert (await client.get("/sessions/missing")).status_code == 404
        assert (await client.post("/sessions/missing/chat", json=body)).status_code == 404


async def test_saved_execution_history(closed_agents):
    async with web_client() as (client, manager, _):
        key = await manager.create()
        trace = manager.get(key).trace
        searches = [
            {"name": "search", "args": {"query": query}, "ok": True, "duration_ms": 25, "result_length": 3}
            for query in ("first", "second")
        ]
        for run, status in [("a", "completed"), ("b", "interrupted")]:
            trace.append(UserMessage(run_id=run, content="private", source="app"))
            trace.append(UserMessage(run_id=run, content=run))
            trace.append(RunStarted(run_id=run, model="fake"))
            trace.append(StepRecord(
                run_id=run, step=1, assistant_content="Searching", reasoning_content="private",
                tool_calls=(
                    ToolCall(id="1", name="exec", arguments={"code": "print(1)"}),
                    ToolCall(id="2", name="exec", arguments={"code": "print(2)"}),
                ),
                tool_results=(
                    ToolResult(tool_call_id="1", name="exec", ok=True, content="1",
                               meta={"sdk_calls": searches, "private": True}),
                    ToolResult(tool_call_id="2", name="exec", ok=False, content="error"),
                ) if run == "a" else (),
            ))
            if run == "a":
                trace.append(StepRecord(run_id=run, step=2, assistant_content="raw reply"))
            trace.append(RunFinished(run_id=run, status=status, duration_s=2.5,
                                     final_answer="answer" if run == "a" else None))
        await manager.close(key)
        response = await client.get(f"/sessions/{key}")
        assert "private" not in response.text and "raw reply" not in response.text
        messages = response.json()["messages"]
        assert [m["content"] for m in messages] == ["a", "answer", "b", "Stopped"]
        step, = messages[1]["steps"]
        assert step["content"] == "Searching"
        first, second = step["tools"]
        assert first["sdk_calls"] == searches and first["output"] == "1"
        assert second["code"] == "print(2)" and second["ok"] is False and not second["sdk_calls"]
        assert messages[3]["steps"][0]["tools"][0]["output"] is None


async def test_interrupt_and_resume(closed_agents, monkeypatch):
    entered, stopping, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def complete(messages, tools):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            stopping.set()
            await asyncio.wait_for(release.wait(), timeout=3)

    async with web_client() as (client, manager, _):
        key = await manager.create()
        session = manager.get(key)
        monkeypatch.setattr(session.agent.llm, "complete", complete)
        url = f"/sessions/{key}"
        stop = f"{url}/interrupt"
        body = {"content": "hello"}
        assert (await client.post(f"{url}/chat", json=body)).status_code == 202
        await asyncio.wait_for(entered.wait(), timeout=2)
        assert (await client.post(stop)).json()["accepted"]
        await asyncio.wait_for(stopping.wait(), timeout=2)
        snapshot = (await client.get(url)).json()
        assert snapshot["state"] == "stopping"
        assert not (await client.post(stop)).json()["accepted"]
        assert (await client.delete(f"{url}?confirm=true")).status_code == 409
        assert (await client.post(f"{url}/chat", json=body)).status_code == 409
        release.set()
        stream = await client.get(f"{url}/events")
        assert '"status": "interrupted"' in stream.text
        assert '"state": "idle"' in stream.text
        assert closed_agents == [session.agent]
        assert (await client.get(url)).json()["messages"][-1]["content"] == "Stopped"
        assert not (await client.post(stop)).json()["accepted"]
        await run(manager, key, "continue")
        history = manager.get(key).trace.history
        assert [e.content for e in history if isinstance(e, UserMessage)] == ["hello", "reset", "continue"]


async def test_disconnect_keeps_running(closed_agents, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()

    async def complete(messages, tools):
        entered.set()
        await asyncio.wait_for(release.wait(), timeout=3)
        return LLMResponse(content="done")

    async with web_client() as (client, manager, _):
        key = await manager.create()
        url = f"/sessions/{key}"
        monkeypatch.setattr(manager.get(key).agent.llm, "complete", complete)
        response = await client.post(f"{url}/chat", json={"content": "hello"})
        assert response.status_code == 202
        await asyncio.wait_for(entered.wait(), timeout=2)
        assert await manager.title(key) == "hello"
        reader = stream_events(manager, key, response.json()["cursor"])
        frame = await anext(reader)
        assert "event: run_started" in frame
        started = json.loads(frame.split("data: ")[1])["started_at"]
        await reader.aclose()
        assert not manager._listeners
        snapshot = (await client.get(url)).json()
        assert snapshot["state"] == "running" and snapshot["active_run"]["started_at"] == started
        release.set()
        assert (await manager.get(key).task).status == "completed"


async def test_live_steps_and_replay(closed_agents, monkeypatch):
    proceed, finish = asyncio.Event(), asyncio.Event()

    async def complete(messages, tools):
        if messages[-1]["role"] == "user":
            await proceed.wait()
            return LLMResponse(
                content="Checking", reasoning_content="private",
                tool_calls=[ToolCall(id="1", name="exec", arguments={"code": "print(42)"})],
            )
        await finish.wait()
        return LLMResponse(content="42")

    async with web_client() as (client, manager, _):
        key = await manager.create()
        url = f"/sessions/{key}"
        agent = manager.get(key).agent
        agent.executor = Executor([FakeProvider(name="exec")])
        monkeypatch.setattr(agent.llm, "complete", complete)
        await client.post(f"{url}/chat", json={"content": "question"})
        try:
            snapshot = (await client.get(url)).json()
            assert snapshot["state"] == "running"
            assert (await client.post(f"{url}/chat", json={"content": "duplicate"})).status_code == 409
            assert (await client.delete(f"{url}?confirm=true")).status_code == 409
            await manager.close_idle(0)
            readers = [stream_events(manager, key, snapshot["cursor"]) for _ in range(2)]
            for reader in readers:
                frame = await anext(reader)
                assert "event: session_state" in frame
                assert json.loads(frame.split("data: ")[1]) == {
                    "state": snapshot["state"], "cursor": snapshot["cursor"],
                }
            proceed.set()
            for reader in readers:
                frame = await asyncio.wait_for(anext(reader), 2)
                assert "event: step" in frame and "private" not in frame
                data = json.loads(frame.split("data: ")[1])
                assert data["tools"][0]["code"] == "print(42)"
            current = (await client.get(url)).json()
            assert current["active_run"]["run_id"] == data.pop("run_id")
            assert current["active_run"]["steps"] == [data]
        finally:
            proceed.set()
            finish.set()
        for reader in readers:
            # No repeated busy state between the tool step and the final answer.
            assert "event: run_finished" in await asyncio.wait_for(anext(reader), 2)
            state = json.loads((await anext(reader)).split("data: ")[1])
            assert state["state"] == "idle"
            assert state["cursor"] == len(manager.get(key).trace.history)
            await reader.aclose()
        stream = await client.get(f"{url}/events", params={"after": current["cursor"]})
        assert "event: step" not in stream.text and stream.text.count("event: run_finished") == 1
        assert '"final_answer": "42"' in stream.text
        restored = (await client.get(url)).json()
        assert restored["active_run"] is None
        assert restored["last_run"] == {"run_id": current["active_run"]["run_id"], "status": "completed"}
        assert not manager._listeners


@pytest.mark.parametrize("first_write", [True, False])
async def test_trace_write_failure(closed_agents, monkeypatch, first_write):
    async with web_client() as (client, manager, _):
        key = await manager.create()
        url = f"/sessions/{key}"
        if not first_write:
            await run(manager, key, "hello")

        trace = manager.get(key).trace
        append = trace.append

        def fail_write(event):
            if first_write or isinstance(event, StepRecord):
                raise TraceWriteError("private")
            append(event)

        monkeypatch.setattr(trace, "append", fail_write)
        response = await client.post(f"{url}/chat", json={"content": "fail"})
        stream = await client.get(f"{url}/events", params={"after": response.json()["cursor"]})
        assert "event: session_error" in stream.text and "private" not in stream.text
        snapshot = (await client.get(url)).json()
        assert snapshot["state"] == "idle" and snapshot["error"]
        assert key in manager.list_sessions()
        assert [m["content"] for m in snapshot["messages"]] == ([] if first_write else ["hello", "first"])
        assert (await run(manager, key, "continue")).status == "completed"
        assert not manager.error(key)


async def test_title_reads_only_metadata(closed_agents, monkeypatch):
    manager = sessions.SessionManager(fake_config)
    key = await manager.create()
    trace = manager.get(key).trace
    await run(manager, key, "问" * 40)
    await run(manager, key, "second")
    await manager.close(key)
    monkeypatch.setattr(manager, "_load", lambda _: pytest.fail("Unexpected history load"))
    assert await manager.title(key) == "问" * 32
    (trace.session_dir / "metadata.json").unlink()
    assert await manager.title(key) == ""


async def test_resume_after_restart(closed_agents):
    async with web_client() as (_, manager, _):
        key = await manager.create()
        first = await run(manager, key, "hello")

    async with web_client(config=None) as (client, manager, _):
        url = f"/sessions/{key}"
        assert (await client.get("/sessions")).json() == [{"session_id": key, "title": "hello"}]
        before = (await client.get(url)).json()["messages"]
        assert before == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "first", "duration_s": first.duration_s},
        ]
        with pytest.raises(KeyError):
            manager.get(key)

        response = await client.post(f"{url}/chat", json={"content": "continue"})
        assert response.json()["title"] is None
        stream = await client.get(f"{url}/events", params={"after": response.json()["cursor"]})
        assert stream.text.count("event: run_started") == 1 and "reset" not in stream.text
        history = manager.get(key).trace.history
        assert [e.content for e in history if isinstance(e, UserMessage)] == ["hello", "reset", "continue"]
        assert (await client.get(url)).json()["messages"] == before + [
            {"role": "user", "content": "continue"},
            {"role": "assistant", "content": "first", "duration_s": history[-1].duration_s},
        ]
        response = await client.post(f"{url}/chat", json={"content": "again"})
        stream = await client.get(f"{url}/events", params={"after": response.json()["cursor"]})
        assert '"final_answer": "second"' in stream.text
    assert len(closed_agents) == 2


async def test_concurrent_resume_opens_one_agent(closed_agents, monkeypatch):
    manager = sessions.SessionManager(fake_config)
    key = await manager.create()
    await run(manager, key, "first")
    await manager.close(key)
    entered, release = asyncio.Event(), asyncio.Event()
    open_search = sessions.open_search_agent

    @asynccontextmanager
    async def slow_open(config):
        entered.set()
        await asyncio.wait_for(release.wait(), timeout=3)
        async with open_search(config) as agent:
            yield agent

    monkeypatch.setattr(sessions, "open_search_agent", slow_open)
    first = asyncio.create_task(run(manager, key, "resume"))
    await asyncio.wait_for(entered.wait(), timeout=2)
    with pytest.raises(sessions.SessionBusyError):
        await run(manager, key, "duplicate")
    with pytest.raises(sessions.SessionBusyError):
        await manager.delete(key)
    release.set()
    await first
    await manager.close_all()
    assert len(closed_agents) == 2


async def test_delete_saved_session(closed_agents):
    manager = sessions.SessionManager(fake_config)
    key = await manager.create()
    directory = manager.get(key).trace.session_dir
    await run(manager, key, "hello")
    await manager.close(key)
    other = await manager.create()
    await manager.delete(key)
    assert not directory.exists()
    assert manager.list_sessions() == [other]
    await manager.delete(other)
    assert len(closed_agents) == 2


async def test_delete_blocks_resume(closed_agents, monkeypatch):
    manager = sessions.SessionManager(fake_config)
    key = await manager.create()
    await run(manager, key, "hello")
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    rmtree = sessions.shutil.rmtree

    def slow_remove(directory):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=3)
        rmtree(directory)

    monkeypatch.setattr(sessions.shutil, "rmtree", slow_remove)
    deletion = asyncio.create_task(manager.delete(key))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        with pytest.raises(sessions.SessionBusyError):
            await run(manager, key, "resume")
        with pytest.raises(sessions.SessionBusyError):
            await manager.delete(key)
    finally:
        release.set()
        await deletion


async def test_unreadable_history_does_not_block_other_sessions(tmp_path, closed_agents):
    root = tmp_path / "runs/web"
    bad = root / ("a" * 32)
    bad.mkdir(parents=True)
    log = bad / "events.jsonl"
    log.write_bytes(b"broken")
    link = root / ("b" * 32)
    link.symlink_to(bad, target_is_directory=True)
    async with web_client() as (client, manager, _):
        good = await manager.create()
        summaries = (await client.get("/sessions")).json()
        assert [s["session_id"] for s in summaries] == [good, bad.name]
        assert (await client.get(f"/sessions/{link.name}")).status_code == 404
        assert (await client.delete(f"/sessions/{link.name}?confirm=true")).status_code == 404
        assert (await client.get(f"/sessions/{bad.name}")).status_code == 500
        response = await client.post(f"/sessions/{bad.name}/chat", json={"content": "continue"})
        assert response.status_code == 500
    assert log.read_bytes() == b"broken"
    assert len(closed_agents) == 1
