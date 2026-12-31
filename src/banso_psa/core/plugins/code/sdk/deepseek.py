"""DeepSeek web tools."""

import asyncio
import random
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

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


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str
    summary: str
    content: str
    site_name: str | None
    site_icon: str | None
    date: str | None
    authority: int = Field(ge=-1, le=4)
    rerank_score: float = Field(ge=0, le=3)


class SearchResponse(BaseModel):
    results: list[SearchResult]


class DeepSeekSDK:
    def __init__(self, api_key: str):
        self._key = api_key
        self._slots = asyncio.Semaphore(8)

    async def __aenter__(self) -> "DeepSeekSDK":
        self._client = httpx.AsyncClient()
        return self

    async def __aexit__(self, *args) -> None:
        await self._client.aclose()

    async def _post(self, tool: str, **payload) -> dict:
        for attempt in range(MAX_RETRIES + 1):
            retry_after = None
            try:
                async with self._slots:
                    response = await self._client.post(
                        f"https://api.deepseek.com/v1/tools/{tool}",
                        headers={"Authorization": f"Bearer {self._key}"},
                        json=payload,
                        timeout=20,
                    )
                response.raise_for_status()
                data = response.json()
                break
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
            except ValueError:
                raise RuntimeError(f"{tool} returned invalid JSON") from None
            await asyncio.sleep(_retry_delay(attempt, retry_after))
        if not isinstance(data, dict):
            raise RuntimeError(f"Invalid {tool} response")
        return data

    async def search(self, query: str, count: int = 10) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip() or len(query) > 10000:
            raise ValueError("query must contain 1–10000 characters and not be blank")
        if type(count) is not int or not 1 <= count <= 50:
            raise ValueError("count must be an integer from 1 to 50")
        data = await self._post("search", query=query, count=count, need_content=False)
        try:
            response = SearchResponse.model_validate(data, strict=True)
        except ValidationError:
            raise RuntimeError("Invalid search results") from None
        return [result.model_dump() for result in response.results]

    async def fetch(self, url: str) -> str:
        if not isinstance(url, str) or len(url) > 8192:
            raise ValueError("Expected a URL of up to 8192 characters")
        parsed = httpx.URL(url)
        if parsed.scheme not in ("http", "https") or not parsed.host or parsed.userinfo:
            raise ValueError("Expected an HTTP(S) URL without credentials")
        data = await self._post("fetch", url=url)
        content = data.get("content")
        if not isinstance(content, str):
            raise RuntimeError("Invalid fetch content")
        return content
