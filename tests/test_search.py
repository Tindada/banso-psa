import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import httpx
import pytest

pytest.importorskip("pydantic_monty")

from banso_psa.app import presets
from banso_psa.app.cli import search
from banso_psa.core.models import LLMResponse, ToolCall, UserMessage
from banso_psa.core.plugins.code.runtime import MontyRuntime
from banso_psa.core.plugins.code.sdk import web
from banso_psa.core.plugins.code.sdk.adapters.deepseek import DeepSeekAdapter
from banso_psa.core.plugins.code.sdk.web import WebSDK
from banso_psa.core.trace import TraceSession

from .fakes import FakeLLM, fake_config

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
        tool = "fetch" if seen else "search"
        assert request.headers["authorization"] == f"Bearer {tool}-key"
        assert request.method == "POST" and request.url.host == f"{tool}.example"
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
    monkeypatch.setenv("LLM_MODEL", "fake")
    for tool in ("SEARCH", "FETCH"):
        monkeypatch.setenv(f"{tool}_PROVIDER", "deepseek")
        monkeypatch.setenv(f"{tool}_API_KEY", f"{tool.lower()}-key")
        monkeypatch.setenv(f"{tool}_API_BASE", f"https://{tool.lower()}.example/v1/tools/")
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.setattr(presets, "LLMClient", lambda **kwargs: llm)
    assert await search._run_cli(SimpleNamespace(task="task", max_steps=2)) == 0
    assert seen == [
        ("/v1/tools/search", {"query": "topic", "count": 10, "need_content": False}),
        ("/v1/tools/fetch", {"url": url}),
    ]
    assert llm.seen_messages[-1][-1]["content"] == "# Article\n"


@pytest.mark.parametrize("invalid", [
    {**HIT, "authority": "3"},
    {**HIT, "authority": 5},
    {**HIT, "rerank_score": -0.1},
    {key: value for key, value in HIT.items() if key != "site_icon"},
])
async def test_search_rejects_malformed_hits(invalid, monkeypatch):
    async def send(self, request, **kwargs):
        return httpx.Response(200, json={"results": [HIT, invalid]}, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with WebSDK(DeepSeekAdapter("secret"), DeepSeekAdapter("secret")) as sdk:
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
    async with WebSDK(DeepSeekAdapter("secret"), DeepSeekAdapter("secret")) as sdk:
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


@pytest.fixture
def retry_sleep(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(web, "asyncio", SimpleNamespace(Semaphore=asyncio.Semaphore, sleep=sleep))
    monkeypatch.setattr(web, "random", SimpleNamespace(random=lambda: 0.25))
    return sleep


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
async def test_fetch_retries_http_status_with_retry_after(status, monkeypatch, retry_sleep):
    requests = []

    async def send(self, request, **kwargs):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(status, headers={"Retry-After": "7"}, request=request)
        return httpx.Response(200, json={"content": "ok"}, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with WebSDK(DeepSeekAdapter("secret"), DeepSeekAdapter("secret")) as sdk:
        assert await sdk.fetch(HIT["url"]) == "ok"
    assert requests == [{"url": HIT["url"]}] * 2
    retry_sleep.assert_awaited_once_with(7)


@pytest.mark.parametrize("failures, delays, message", [
    ([429] * 4, [1.25, 2.25, 4.25], "search failed (HTTP 429)"),
    ([429, httpx.ConnectError, httpx.ConnectTimeout, httpx.ConnectError],
     [1.25, 2.25, 4.25], "search request failed or timed out"),
    ([404], [], "search failed (HTTP 404)"),
    ([httpx.ReadTimeout], [], "search request failed or timed out"),
    ([httpx.WriteError], [], "search request failed or timed out"),
])
async def test_search_retry_limit_and_errors(failures, delays, message, monkeypatch, retry_sleep):
    pending = iter(failures)

    async def send(self, request, **kwargs):
        failure = next(pending)
        if isinstance(failure, int):
            return httpx.Response(failure, headers={"Retry-After": "invalid"}, text="secret", request=request)
        raise failure("secret")

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with WebSDK(DeepSeekAdapter("secret"), DeepSeekAdapter("secret")) as sdk:
        with pytest.raises(RuntimeError) as exc:
            await sdk.search("topic")
    assert str(exc.value) == message
    assert not list(pending)
    assert retry_sleep.await_args_list == [call(delay) for delay in delays]


def test_retry_after_http_date(monkeypatch):
    clock = Mock()
    clock.now.return_value = datetime(1994, 11, 6, 8, 49, tzinfo=UTC)
    monkeypatch.setattr(web, "datetime", clock)
    assert web._retry_delay(0, "Sun, 06 Nov 1994 08:49:37 GMT") == 37
    assert web._retry_delay(0, "Sun, 06 Nov 1994 08:48:37 GMT") == 0
    assert web._retry_delay(0, "0") == 0


async def test_backoff_releases_slot_and_propagates_cancellation(monkeypatch, retry_sleep):
    waiting = asyncio.Event()
    calls = []

    async def send(self, request, **kwargs):
        calls.append(request.url.path)
        if request.url.path.endswith("/fetch"):
            return httpx.Response(429, request=request)
        return httpx.Response(200, json={"results": []}, request=request)

    async def sleep(delay):
        waiting.set()
        await asyncio.Event().wait()

    retry_sleep.side_effect = sleep
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with WebSDK(DeepSeekAdapter("secret"), DeepSeekAdapter("secret")) as sdk:
        sdk._slots = asyncio.Semaphore(1)
        task = asyncio.create_task(sdk.fetch(HIT["url"]))
        try:
            async with asyncio.timeout(2):
                await waiting.wait()
                assert await sdk.search("topic") == []
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert calls == ["/v1/tools/fetch", "/v1/tools/search"]


async def test_search_session_shares_variables_across_turns(tmp_path, monkeypatch):
    llm = FakeLLM([
        LLMResponse(tool_calls=[ToolCall(id="a", name="exec", arguments={"code": "n = 41"})]),
        LLMResponse(content="stored"),
        LLMResponse(tool_calls=[ToolCall(id="b", name="exec", arguments={"code": "print(n + 1)"})]),
        LLMResponse(content="42"),
    ])
    monkeypatch.setattr(presets, "LLMClient", lambda **kwargs: llm)
    async with presets.open_search_agent(fake_config()) as agent:
        session = TraceSession.create(tmp_path)
        assert (await agent.run("store", session)).status == "completed"
        assert (await agent.run("increment", session)).final_answer == "42"
        assert llm.seen_messages[-1][-1]["content"].strip() == "42"


async def test_search_records_one_reset_notice_per_resume(tmp_path, monkeypatch):
    llm = FakeLLM([LLMResponse(content="ok") for _ in range(5)])
    monkeypatch.setattr(presets, "LLMClient", lambda **kwargs: llm)
    session = TraceSession.create(tmp_path)
    for tasks in [("one", "two"), ("three", "four"), ("five",)]:
        async with presets.open_search_agent(fake_config()) as agent:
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
