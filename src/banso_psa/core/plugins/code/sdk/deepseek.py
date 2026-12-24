"""DeepSeek web tools."""

import asyncio
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError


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
        async with self._slots:
            try:
                response = await self._client.post(
                    f"https://api.deepseek.com/v1/tools/{tool}",
                    headers={"Authorization": f"Bearer {self._key}"},
                    json=payload,
                    timeout=20,
                )
                response.raise_for_status()
                data = response.json()
            except httpx.HTTPStatusError as exc:
                raise RuntimeError(f"{tool} failed (HTTP {exc.response.status_code})") from None
            except httpx.RequestError:
                raise RuntimeError(f"{tool} request failed or timed out") from None
            except ValueError:
                raise RuntimeError(f"{tool} returned invalid JSON") from None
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
