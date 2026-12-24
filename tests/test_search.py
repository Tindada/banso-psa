import json
from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("pydantic_monty")

from banso_psa.app import presets
from banso_psa.app.cli import search
from banso_psa.core.config import AgentConfig
from banso_psa.core.models import LLMResponse, ToolCall, UserMessage
from banso_psa.core.plugins.code.runtime import MontyRuntime
from banso_psa.core.plugins.code.sdk.deepseek import DeepSeekSDK
from banso_psa.core.trace import TraceSession

from .fakes import FakeLLM

HIT = {
    "title": "Article", "url": "https://example.org/",
    "snippet": "Excerpt", "summary": "Summary", "content": "",
    "site_name": None, "site_icon": None, "date": None,
    "authority": -1, "rerank_score": 1.5,
}


async def test_search_cli_uses_only_injected_sdk(tmp_path, monkeypatch):
    url = HIT["url"]
    seen = []

    async def send(self, request, **kwargs):
        assert request.headers["authorization"] == "Bearer search-key"
        assert request.method == "POST" and request.url.host == "api.deepseek.com"
        seen.append((request.url.path, json.loads(request.content)))
        data = {"results": [HIT]} if len(seen) == 1 else {"content": "# Article"}
        return httpx.Response(200, json=data, request=request)

    llm = FakeLLM([
        LLMResponse(tool_calls=[ToolCall(id="1", name="exec", arguments={
            "code": 'hits = await search("topic")\nprint(await fetch(hits[0]["url"]))',
        })]),
        LLMResponse(content="done"),
    ])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "search-key")
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.setattr(presets, "LLMClient", lambda **kwargs: llm)
    assert await search._run_cli(SimpleNamespace(task="task", model="fake", max_steps=2)) == 0
    assert seen == [
        ("/v1/tools/search", {"query": "topic", "count": 10, "need_content": False}),
        ("/v1/tools/fetch", {"url": url}),
    ]
    assert llm.seen_messages[-1][-1]["content"] == "# Article\n"


@pytest.mark.parametrize("invalid", [
    {"url": "https://example.org/"},
    {**HIT, "authority": "3"},
    {**HIT, "authority": 5},
    {**HIT, "rerank_score": -0.1},
])
async def test_search_rejects_malformed_hits(invalid, monkeypatch):
    async def send(self, request, **kwargs):
        return httpx.Response(200, json={"results": [HIT, invalid]}, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with DeepSeekSDK("secret") as sdk:
        with pytest.raises(RuntimeError, match="^Invalid search results$"):
            await sdk.search("topic")


async def test_search_rejects_invalid_arguments_and_handles_errors(monkeypatch):
    async def send(self, request, **kwargs):
        query = json.loads(request.content)["query"]
        if query == "timeout":
            raise httpx.ReadTimeout("secret")
        if query == "error":
            return httpx.Response(403, text="secret", request=request)
        return httpx.Response(200, json={"results": []}, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with DeepSeekSDK("secret") as sdk:
        async with MontyRuntime.open({"search": sdk.search, "fetch": sdk.fetch}) as runtime:
            for code, expected in [
                ('await search("topic", need_content=True)', "unexpected keyword argument"),
                ('await search("x", 51)', "count must be an integer"),
                ('await fetch("file:///tmp")', "Expected an HTTP(S) URL"),
                ('await search("timeout")', "search request failed or timed out"),
                ('await search("error")', "search failed (HTTP 403)"),
            ]:
                ok, output = await runtime.execute(code)
                assert not ok and expected in output.content, code
                assert "secret" not in output.content
            ok, output = await runtime.execute('print(await search("none"))')
            assert ok and output.content == "[]\n"


async def test_search_session_shares_variables_across_turns(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake")
    llm = FakeLLM([
        LLMResponse(tool_calls=[ToolCall(id="a", name="exec", arguments={"code": "n = 41"})]),
        LLMResponse(content="stored"),
        LLMResponse(tool_calls=[ToolCall(id="b", name="exec", arguments={"code": "print(n + 1)"})]),
        LLMResponse(content="42"),
    ])
    monkeypatch.setattr(presets, "LLMClient", lambda **kwargs: llm)
    async with presets.open_search_agent(AgentConfig("fake")) as agent:
        session = TraceSession.create(tmp_path)
        assert (await agent.run("store", session)).status == "completed"
        assert (await agent.run("increment", session)).final_answer == "42"
        assert llm.seen_messages[-1][-1]["content"].strip() == "42"


async def test_search_records_one_reset_notice_per_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake")
    llm = FakeLLM([LLMResponse(content="ok") for _ in range(5)])
    monkeypatch.setattr(presets, "LLMClient", lambda **kwargs: llm)
    session = TraceSession.create(tmp_path)
    for tasks in [("one", "two"), ("three", "four"), ("five",)]:
        async with presets.open_search_agent(AgentConfig("fake")) as agent:
            for task in tasks:
                await agent.run(task, session)
        session = TraceSession.load(session.session_dir)

    messages = [e for e in session.history if isinstance(e, UserMessage)]
    assert [e.content for e in messages] == [
        "one", "two", presets.SANDBOX_RESET, "three", "four", presets.SANDBOX_RESET, "five",
    ]
    assert [e.run_id for e in messages if e.source == "app"] == [
        e.run_id for e in messages if e.content in ("three", "five")
    ]
    assert [m["content"] for m in llm.seen_messages[-1] if m["role"] == "user"] == [e.content for e in messages]
