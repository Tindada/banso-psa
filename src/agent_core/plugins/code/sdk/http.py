"""Direct HTTP downloads, isolated from the DeepSeek API client."""

import asyncio
import socket
from ipaddress import ip_address

import aiohttp
from yarl import URL

MAX_BYTES = 5_000_000
MAX_REDIRECTS = 5


def _public_socket(addr_info):
    # Check the exact numeric address aiohttp will connect to, including DNS results.
    family, kind, proto, _, address = addr_info
    ip = ip_address(address[0])
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if not ip.is_global or ip.is_multicast or ip.is_reserved:
        raise ValueError("Only public IP addresses are allowed")
    return socket.socket(family, kind, proto)


def _validate(url: URL) -> None:
    if (
        url.scheme not in {"http", "https"} or not url.raw_host
        or url.raw_user is not None or url.raw_password is not None or len(str(url)) > 8192
    ):
        raise ValueError("Expected an HTTP(S) URL without credentials, up to 8192 characters")


class HttpSDK:
    def __init__(self):
        self._slots = asyncio.Semaphore(8)

    async def __aenter__(self) -> "HttpSDK":
        self._client = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(socket_factory=_public_socket),
            cookie_jar=aiohttp.DummyCookieJar(),
            trust_env=False,
        )
        return self

    async def __aexit__(self, *args) -> None:
        await self._client.close()

    async def get(self, url: str) -> dict:
        if not isinstance(url, str) or not url.strip() or len(url) > 8192:
            raise ValueError("Expected a URL of up to 8192 characters")
        async with self._slots:
            try:
                async with asyncio.timeout(20):
                    return await self._download(URL(url))
            except TimeoutError:
                raise TimeoutError("GET request timed out") from None
            except aiohttp.ClientError:
                raise RuntimeError("GET request failed") from None

    async def _download(self, target: URL) -> dict:
        for _ in range(MAX_REDIRECTS + 1):
            _validate(target)
            async with self._client.get(target, allow_redirects=False) as response:
                location = response.headers.get("Location")
                if location and response.status in {301, 302, 303, 307, 308}:
                    target = target.join(URL(location))
                    continue
                body = bytearray()
                async for chunk in response.content.iter_chunked(65536):
                    if len(body) + len(chunk) > MAX_BYTES:
                        raise ValueError("Response exceeds 5 MB")
                    body.extend(chunk)
                return {
                    "url": str(response.url),
                    "status": response.status,
                    "headers": {k.lower(): v for k, v in response.headers.items()},
                    "content": bytes(body),
                }
        raise RuntimeError("Too many redirects")
