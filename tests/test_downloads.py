from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

pytest.importorskip("pydantic_monty")
aiohttp = pytest.importorskip("aiohttp")

from agent_core.plugins.code.runtime import MontyRuntime
from agent_core.plugins.code.sdk import http


def mock_download(monkeypatch, *responses):
    replies = iter(responses)

    @asynccontextmanager
    async def get(self, url, *, allow_redirects):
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


@pytest.mark.parametrize("url", [
    "http://127.0.0.1", "http://[::1]", "http://[::ffff:127.0.0.1]",
    "http://169.254.169.254", "http://10.0.0.1", "file:///private", "https://user:pass@example.org",
])
async def test_get_blocks_nonpublic_targets(url):
    async with http.HttpSDK() as sdk:
        with pytest.raises(ValueError, match="public IP|HTTP"):
            await sdk.get(url)
