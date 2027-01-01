import json

import httpx
import pytest

from banso_psa.core.plugins.code.sdk.adapters.deepseek import DeepSeekAdapter
from banso_psa.core.plugins.code.sdk.web import WebSDK


HIT = {
    "title": "Title", "url": "https://example.org", "snippet": "Short", "summary": "Long",
    "content": "", "site_name": "Example", "site_icon": "https://example.org/icon",
    "date": None, "authority": 3, "rerank_score": 1.5,
}


def test_deepseek_protocol():
    adapter = DeepSeekAdapter("secret")
    request = adapter.build_search("topic", 3)
    assert str(request.url) == "https://api.deepseek.com/v1/tools/search"
    assert request.headers["authorization"] == "Bearer secret"
    assert json.loads(request.content) == {"query": "topic", "count": 3, "need_content": False}
    hits = [HIT, {**HIT, "summary": "", "authority": -1}]
    response = httpx.Response(200, json={"results": hits})
    results = adapter.parse_search(response)
    assert results == hits
    assert list(results[0]) == list(HIT)
    assert "secret" not in repr(adapter)


async def test_mixed_protocols(monkeypatch):
    class PlainTextFetch:
        def build_fetch(self, url):
            return httpx.Request("GET", "https://reader.example", params={"page": url})

        def parse_fetch(self, response):
            return response.text

    async def send(self, request):
        if request.method == "GET":
            assert request.url.host == "reader.example"
            assert request.url.params["page"] == "https://example.org"
            assert "authorization" not in request.headers
            return httpx.Response(200, text="Article", request=request)
        return httpx.Response(200, json={"results": [HIT, HIT]}, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with WebSDK(DeepSeekAdapter("secret"), PlainTextFetch()) as web:
        results = await web.search("topic", 1)
        assert results == [HIT, HIT]  # count is sent upstream, never applied as a local slice.
        assert await web.fetch(results[0]["url"]) == "Article"


async def test_invalid_response_is_redacted(monkeypatch):
    async def send(self, request):
        return httpx.Response(200, text="secret", request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    adapter = DeepSeekAdapter("secret")
    async with WebSDK(adapter, adapter) as web:
        with pytest.raises(RuntimeError, match="^fetch returned invalid JSON$"):
            await web.fetch("https://example.org")
        with pytest.raises(RuntimeError, match="^search returned invalid JSON$"):
            await web.search("topic")
