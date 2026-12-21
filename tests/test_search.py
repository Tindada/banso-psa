import json
from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("pydantic_monty")

from agent_core.cli import search
from agent_core.models import LLMResponse, ToolCall
from agent_core.plugins.code.runtime import MontyRuntime
from agent_core.plugins.code.sdk.deepseek import DeepSeekSDK

from .fakes import FakeLLM


async def test_search_cli_uses_only_injected_sdk(tmp_path, monkeypatch):
    url = "https://example.org/"
    seen = []

    async def send(self, request, **kwargs):
        assert request.headers["authorization"] == "Bearer search-key"
        assert request.method == "POST" and request.url.host == "api.deepseek.com"
        seen.append((request.url.path, json.loads(request.content)))
        data = {"results": [{"url": url}]} if len(seen) == 1 else {"content": "# Article"}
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
    monkeypatch.setattr(search, "LLMClient", lambda **kwargs: llm)
    assert await search._run_cli(SimpleNamespace(task="task", model="fake", max_steps=2)) == 0
    assert seen == [
        ("/v1/tools/search", {"query": "topic", "count": 10, "need_content": False}),
        ("/v1/tools/fetch", {"url": url}),
    ]
    assert llm.seen_messages[-1][-1]["content"] == "# Article\n"


async def test_search_rejects_invalid_arguments_and_handles_errors():
    def respond(request):
        query = json.loads(request.content)["query"]
        if query == "timeout":
            raise httpx.ReadTimeout("secret")
        if query == "error":
            return httpx.Response(403, text="secret")
        return httpx.Response(200, json={"results": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        sdk = DeepSeekSDK(client, "secret")
        async with MontyRuntime.open({"search": sdk.search, "fetch": sdk.fetch}) as runtime:
            for code in [
                'await search("topic", need_content=True)', 'await search("x", 51)',
                'await fetch("file:///tmp")', 'await search("timeout")', 'await search("error")',
            ]:
                ok, output = await runtime.execute(code)
                assert not ok and output.content and "secret" not in output.content
            ok, output = await runtime.execute('print(await search("none"))')
            assert ok and output.content == "[]\n"
