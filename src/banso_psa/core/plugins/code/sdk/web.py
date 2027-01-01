"""Shared web tool validation, concurrency and retry policy."""

import asyncio
import random
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx

from .adapters.base import FetchAdapter, SearchAdapter, SearchResult

MAX_RETRIES = 3
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        value = retry_after.strip()
        try:
            if value.isascii() and value.isdigit():
                return float(int(value))
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=UTC)
            return max(0.0, (when - datetime.now(UTC)).total_seconds())
        except (ValueError, OverflowError):
            pass
    return 2**attempt + random.random()


class WebSDK:
    def __init__(self, search: SearchAdapter, fetch: FetchAdapter):
        self._search = search
        self._fetch = fetch
        self._slots = asyncio.Semaphore(8)

    async def __aenter__(self) -> "WebSDK":
        self._client = httpx.AsyncClient(timeout=20)
        return self

    async def __aexit__(self, *args) -> None:
        await self._client.aclose()

    async def _send(self, tool: str, request: httpx.Request) -> httpx.Response:
        for attempt in range(MAX_RETRIES + 1):
            retry_after = None
            try:
                async with self._slots:
                    response = await self._client.send(request)
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status not in RETRYABLE_STATUS or attempt == MAX_RETRIES:
                    raise RuntimeError(f"{tool} failed (HTTP {status})") from None
                retry_after = exc.response.headers.get("Retry-After")
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if attempt == MAX_RETRIES:
                    raise RuntimeError(f"{tool} request failed or timed out") from None
            except httpx.RequestError:
                raise RuntimeError(f"{tool} request failed or timed out") from None
            await asyncio.sleep(_retry_delay(attempt, retry_after))
        raise AssertionError("Retry loop exhausted")

    async def search(self, query: str, count: int = 10) -> list[SearchResult]:
        if not isinstance(query, str) or not query.strip() or len(query) > 10000:
            raise ValueError("query must contain 1–10000 characters and not be blank")
        if type(count) is not int or not 1 <= count <= 50:
            raise ValueError("count must be an integer from 1 to 50")
        request = self._search.build_search(query, count)
        response = await self._send("search", request)
        try:
            return self._search.parse_search(response)
        except ValueError:
            raise RuntimeError("Invalid search results") from None

    async def fetch(self, url: str) -> str:
        if not isinstance(url, str) or len(url) > 8192:
            raise ValueError("Expected a URL of up to 8192 characters")
        parsed = httpx.URL(url)
        if parsed.scheme not in ("http", "https") or not parsed.host or parsed.userinfo:
            raise ValueError("Expected an HTTP(S) URL without credentials")
        request = self._fetch.build_fetch(url)
        response = await self._send("fetch", request)
        try:
            return self._fetch.parse_fetch(response)
        except ValueError:
            raise RuntimeError("Invalid fetch content") from None
