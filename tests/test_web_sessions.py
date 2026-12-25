import asyncio
import threading
from contextlib import asynccontextmanager

import pytest

from banso_psa.app.web import sessions
from banso_psa.core.agent import Agent
from banso_psa.core.executor import Executor
from banso_psa.core.models import LLMResponse, RunFinished, RunStarted, StepRecord, ToolCall, ToolResult, UserMessage
from tests.fakes import FakeLLM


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

    monkeypatch.setattr(sessions.AgentConfig, "from_env", lambda: sessions.AgentConfig("fake"))
    monkeypatch.setattr(sessions, "open_search_agent", fake_search)
    return closed


async def test_independent_conversations_and_cleanup(closed_agents):
    manager = sessions.SessionManager()
    a = await manager.create()
    b = await manager.create()
    assert manager.list_sessions() == [a, b]

    first, second = manager.get(a), manager.get(b)
    assert (await first.run("hello")).final_answer == "first"
    assert not second.trace.history
    assert (await first.run("again")).final_answer == "second"
    assert first.agent.llm.seen_messages[1][1]["content"] == "hello"

    await manager.close(a)
    assert closed_agents == [first.agent]
    with pytest.raises(KeyError):
        manager.get(a)
    with pytest.raises(RuntimeError):
        await first.run("closed")
    assert (await second.run("other")).final_answer == "first"
    await manager.close_all()
    assert closed_agents == [first.agent, second.agent]
    assert set(manager.list_sessions()) == {a, b}


async def test_idle_session_cleanup(closed_agents):
    manager = sessions.SessionManager()
    key = await manager.create()
    await manager.run(key, "hello")
    session = manager.get(key)
    session.idle_since -= 1800
    await manager.history(key)
    await manager.close_idle(1800)
    assert closed_agents == [session.agent]
    assert (await manager.history(key))[0] == session.trace.history
    await manager.run(key, "continue")
    assert manager.get(key).agent is not session.agent
    await manager.close_all()


async def test_running_session_not_closed(closed_agents, monkeypatch):
    manager = sessions.SessionManager()
    key = await manager.create()
    session = manager.get(key)

    async def complete(messages, tools):
        session.idle_since -= 1800
        await manager.close_idle(1800)
        return LLMResponse(content="done")

    monkeypatch.setattr(session.agent.llm, "complete", complete)
    result = await manager.run(key, "hello")
    assert result.final_answer == "done"
    await manager.close_idle(1800)
    assert not closed_agents
    await manager.close_all()


@asynccontextmanager
async def web_client():
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from banso_psa.app.web.app import app

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client, app.state.manager


async def test_session_routes(closed_agents):
    async with web_client() as (client, manager):
        assert (await client.get("/sessions")).json() == []
        key = (await client.post("/sessions")).json()["session_id"]
        url = f"/sessions/{key}"
        assert (await client.get(url)).json()["messages"] == []
        body = {"content": "hello"}
        delete_url = f"{url}?confirm=true"
        async with manager.get(key).trace.run_lock:
            assert (await client.get(url)).json()["busy"]
            assert (await client.post(f"{url}/chat", json=body)).status_code == 409
            assert (await client.delete(delete_url)).status_code == 409
        assert (await client.post(f"{url}/chat", json=body)).json()["message"] == "first"
        assert (await client.delete(url)).status_code == 400
        assert (await client.delete(delete_url)).status_code == 204
        assert (await client.get(url)).status_code == 404
        assert (await client.delete(delete_url)).status_code == 404
        assert (await client.get("/sessions/missing")).status_code == 404
        assert (await client.post("/sessions/missing/chat", json=body)).status_code == 404


async def test_saved_execution_history(closed_agents):
    async with web_client() as (client, manager):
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

    async with web_client() as (client, manager):
        key = await manager.create()
        session = manager.get(key)
        monkeypatch.setattr(session.agent.llm, "complete", complete)
        url = f"/sessions/{key}"
        stop = f"{url}/interrupt"
        body = {"content": "hello"}
        chat = asyncio.create_task(client.post(f"{url}/chat", json=body))
        await asyncio.wait_for(entered.wait(), timeout=2)
        assert (await client.post(stop)).json()["accepted"]
        await asyncio.wait_for(stopping.wait(), timeout=2)
        assert not (await client.get(url)).json()["interruptible"]
        assert not (await client.post(stop)).json()["accepted"]
        assert (await client.delete(f"{url}?confirm=true")).status_code == 409
        assert (await client.post(f"{url}/chat", json=body)).status_code == 409
        release.set()
        assert (await chat).json() == {"status": "interrupted", "message": "Stopped"}
        assert closed_agents == [session.agent]
        assert (await client.get(url)).json()["messages"][-1]["content"] == "Stopped"
        assert not (await client.post(stop)).json()["accepted"]
        await manager.run(key, "continue")
        history = manager.get(key).trace.history
        assert [e.content for e in history if isinstance(e, UserMessage)] == ["hello", "reset", "continue"]


async def test_disconnect_keeps_running(closed_agents, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()

    async def complete(messages, tools):
        entered.set()
        await asyncio.wait_for(release.wait(), timeout=3)
        return LLMResponse(content="done")

    async with web_client() as (client, manager):
        key = await manager.create()
        url = f"/sessions/{key}"
        monkeypatch.setattr(manager.get(key).agent.llm, "complete", complete)
        chat = asyncio.create_task(client.post(f"{url}/chat", json={"content": "hello"}))
        await asyncio.wait_for(entered.wait(), timeout=2)
        chat.cancel()
        with pytest.raises(asyncio.CancelledError):
            await chat
        assert (await client.get(url)).json()["interruptible"]
        release.set()
        assert (await manager.get(key).current_task).status == "completed"


async def test_title_backfill_without_reloading_history(closed_agents, monkeypatch):
    manager = sessions.SessionManager()
    key = await manager.create()
    trace = manager.get(key).trace
    await manager.run(key, "问" * 40)
    await manager.run(key, "second")
    await manager.close(key)
    assert trace.read_metadata(trace.session_dir)["title"] == "问" * 32
    (trace.session_dir / "metadata.json").unlink()
    await manager.title(key)
    monkeypatch.setattr(manager, "_load", lambda _: pytest.fail("Unexpected history load"))
    assert await manager.title(key) == "问" * 32


async def test_resume_after_restart(closed_agents):
    async with web_client() as (_, manager):
        key = await manager.create()
        await manager.run(key, "hello")

    async with web_client() as (client, manager):
        url = f"/sessions/{key}"
        assert (await client.get("/sessions?details=true")).json() == [{"session_id": key, "title": "hello"}]
        before = (await client.get(url)).json()["messages"]
        assert before == [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "first"}]
        with pytest.raises(KeyError):
            manager.get(key)

        await client.post(f"{url}/chat", json={"content": "continue"})
        assert [e.content for e in manager.get(key).trace.history if isinstance(e, UserMessage)] == [
            "hello", "reset", "continue",
        ]
        assert (await client.get(url)).json()["messages"] == before + [
            {"role": "user", "content": "continue"}, {"role": "assistant", "content": "first"},
        ]
        assert (await client.post(f"{url}/chat", json={"content": "again"})).json()["message"] == "second"
    assert len(closed_agents) == 2


async def test_concurrent_resume_opens_one_agent(closed_agents, monkeypatch):
    manager = sessions.SessionManager()
    key = await manager.create()
    await manager.run(key, "first")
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
    first = asyncio.create_task(manager.run(key, "resume"))
    await asyncio.wait_for(entered.wait(), timeout=2)
    with pytest.raises(sessions.SessionBusyError):
        await manager.run(key, "duplicate")
    with pytest.raises(sessions.SessionBusyError):
        await manager.delete(key)
    release.set()
    await first
    await manager.close_all()
    assert len(closed_agents) == 2


async def test_delete_saved_session(closed_agents):
    manager = sessions.SessionManager()
    key = await manager.create()
    directory = manager.get(key).trace.session_dir
    await manager.run(key, "hello")
    await manager.close(key)
    other = await manager.create()
    await manager.delete(key)
    assert not directory.exists()
    assert manager.list_sessions() == [other]
    await manager.delete(other)
    assert len(closed_agents) == 2


async def test_delete_blocks_resume(closed_agents, monkeypatch):
    manager = sessions.SessionManager()
    key = await manager.create()
    await manager.run(key, "hello")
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
            await manager.run(key, "resume")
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
    async with web_client() as (client, manager):
        good = await manager.create()
        summaries = (await client.get("/sessions?details=true")).json()
        assert {s["session_id"] for s in summaries} == {good, bad.name}
        assert (await client.get(f"/sessions/{link.name}")).status_code == 404
        assert (await client.delete(f"/sessions/{link.name}?confirm=true")).status_code == 404
        assert (await client.get(f"/sessions/{bad.name}")).status_code == 500
        response = await client.post(f"/sessions/{bad.name}/chat", json={"content": "continue"})
        assert response.status_code == 500
    assert log.read_bytes() == b"broken"
    assert len(closed_agents) == 1
