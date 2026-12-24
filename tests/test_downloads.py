from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

pytest.importorskip("pydantic_monty")
aiohttp = pytest.importorskip("aiohttp")

from banso_psa.core.plugins.code.runtime import MontyRuntime
from banso_psa.core.plugins.code.sdk import http


def mock_download(monkeypatch, *responses):
    replies = iter(responses)
    proxies = []

    @asynccontextmanager
    async def get(self, url, *, proxy, allow_redirects):
        proxies.append(proxy)
        assert not allow_redirects
        status, headers, chunks = next(replies)

        async def stream(size):
            for chunk in chunks:
                yield chunk

        yield SimpleNamespace(
            url=url, status=status, headers=headers,
            content=SimpleNamespace(iter_chunked=stream),
        )

    monkeypatch.setattr(aiohttp.ClientSession, "get", get)
    return proxies


async def test_binary_download_across_execs(monkeypatch):
    mock_download(monkeypatch, (200, {}, [bytes([0, 255, 65])]))
    async with http.HttpSDK() as sdk:
        async with MontyRuntime.open({"get": sdk.get}) as runtime:
            ok, output = await runtime.execute(
                'from pathlib import Path\nr = await get("https://example.org/report")\n'
                'Path("report.bin").write_bytes(r["content"])'
            )
            assert ok and not output.content
            ok, output = await runtime.execute('print(list(Path("report.bin").read_bytes()))')
            assert ok and output.content == "[0, 255, 65]\n"


async def test_redirect_status_and_download_limit(monkeypatch):
    monkeypatch.setattr(http, "MAX_BYTES", 6)
    mock_download(monkeypatch,
        (302, {"Location": "/next"}, []),
        (404, {"Content-Type": "text/html"}, [b"<html>"]),
        (200, {}, [b"1234", b"567"]),
        (301, {"Location": "file:///private"}, []),
    )
    async with http.HttpSDK() as sdk:
        assert await sdk.get("https://example.org/start") == {
            "url": "https://example.org/next", "status": 404,
            "headers": {"content-type": "text/html"}, "content": b"<html>",
        }
        with pytest.raises(ValueError, match="exceeds"):
            await sdk.get("https://example.org/large")
        with pytest.raises(ValueError, match="HTTP"):
            await sdk.get("https://example.org/bad")


async def test_proxy_follows_redirect_scheme(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://localhost:8080")
    monkeypatch.setenv("HTTPS_PROXY", "http://localhost:8081")
    proxies = mock_download(monkeypatch,
        (301, {"Location": "https://example.org/"}, []),
        (200, {}, []),
    )
    async with http.HttpSDK() as sdk:
        await sdk.get("http://example.org/")
    assert proxies == ["http://localhost:8080", "http://localhost:8081"]


async def test_direct_without_matching_proxy(monkeypatch):
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://localhost:8080")
    proxies = mock_download(monkeypatch, (200, {}, []))
    async with http.HttpSDK() as sdk:
        await sdk.get("https://example.org/")
    assert proxies == [None]


@pytest.mark.parametrize("url", ["file:///private", "https://user:pass@example.org"])
async def test_get_rejects_invalid_urls(url):
    async with http.HttpSDK() as sdk:
        with pytest.raises(ValueError, match="HTTP"):
            await sdk.get(url)
