from contextlib import asynccontextmanager

import pytest

from agent_app.web import sessions
from agent_core.agent import Agent
from agent_core.executor import Executor
from agent_core.models import LLMResponse
from agent_core.trace import TraceSession
from tests.fakes import FakeLLM


@pytest.fixture
def closed_sessions(monkeypatch, tmp_path):
    closed = []

    @asynccontextmanager
    async def fake_search(config, *, runs_dir):
        trace = TraceSession(tmp_path)
        model = FakeLLM([LLMResponse(content="first"), LLMResponse(content="second")])
        try:
            yield Agent(Executor([]), model), trace
        finally:
            closed.append(trace.session_id)

    monkeypatch.setattr(sessions.AgentConfig, "from_env", lambda: sessions.AgentConfig("fake"))
    monkeypatch.setattr(sessions, "open_search_session", fake_search)
    return closed


async def test_independent_conversations_and_cleanup(closed_sessions):
    closed = closed_sessions
    manager = sessions.SessionManager()
    a = await manager.create()
    b = await manager.create()
    assert manager.list_sessions() == [a, b]

    first = manager.get(a)
    assert (await first.run("hello")).final_answer == "first"
    assert not manager.get(b).trace.history
    assert (await manager.get(a).run("again")).final_answer == "second"
    assert first.agent.llm.seen_messages[1][1]["content"] == "Task: hello"

    await manager.close(a)
    assert closed == [a]
    with pytest.raises(KeyError):
        manager.get(a)
    with pytest.raises(RuntimeError):
        await first.run("closed")
    assert (await manager.get(b).run("other")).final_answer == "first"
    await manager.close_all()
    assert closed == [a, b]
    assert manager.list_sessions() == []


async def test_session_routes(closed_sessions):
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from agent_app.web.app import app

    closed = closed_sessions
    body = {"content": "hello"}
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/sessions")).json() == []
            a, b = [(await client.post("/sessions")).json()["session_id"] for _ in range(2)]
            assert (await client.get("/sessions")).json() == [a, b]
            url = f"/sessions/{a}/chat"
            assert (await client.post(url, json=body)).json()["message"] == "first"
            assert (await client.post(url, json=body)).json()["message"] == "second"
            assert (await client.get("/sessions?details=true")).json() == [
                {"session_id": a, "title": "hello"}, {"session_id": b, "title": ""}
            ]
            assert (await client.get(f"/sessions/{a}")).json() == {
                "busy": False,
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "first"},
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "second"},
                ],
            }
            assert (await client.get(f"/sessions/{b}")).json()["messages"] == []
            async with app.state.manager.get(a).trace.run_lock:
                assert (await client.get(f"/sessions/{a}")).json()["busy"]
                assert (await client.post(url, json=body)).status_code == 409
            assert (await client.delete(f"/sessions/{a}")).status_code == 204
            assert (await client.get(f"/sessions/{a}")).status_code == 404
            assert (await client.post(url, json=body)).status_code == 404
            assert (await client.delete(f"/sessions/{a}")).status_code == 404
            assert (await client.post(f"/sessions/{b}/chat", json=body)).json()["message"] == "first"
    assert closed == [a, b]
