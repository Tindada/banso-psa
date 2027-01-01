"""DeepSeek web tools protocol."""

from dataclasses import dataclass, field
from typing import cast

import httpx
from pydantic import BaseModel, Field

from .base import SearchResult


def _json_object(response: httpx.Response, tool: str) -> dict:
    try:
        data = response.json()
    except ValueError:
        raise RuntimeError(f"{tool} returned invalid JSON") from None
    if not isinstance(data, dict):
        raise RuntimeError(f"Invalid {tool} response")
    return data


class DeepSeekSearchResult(BaseModel):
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
    results: list[DeepSeekSearchResult]


class FetchResponse(BaseModel):
    content: str


@dataclass(frozen=True)
class DeepSeekAdapter:
    api_key: str = field(repr=False)
    api_base: str | None = None

    def _build(self, tool: str, **payload) -> httpx.Request:
        base = self.api_base or "https://api.deepseek.com/v1/tools"
        return httpx.Request(
            "POST",
            f"{base.rstrip('/')}/{tool}",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
        )

    def build_search(self, query: str, count: int) -> httpx.Request:
        return self._build("search", query=query, count=count, need_content=False)

    def parse_search(self, response: httpx.Response) -> list[SearchResult]:
        data = _json_object(response, "search")
        results = SearchResponse.model_validate(data, strict=True).results
        return [cast(SearchResult, item.model_dump()) for item in results]

    def build_fetch(self, url: str) -> httpx.Request:
        return self._build("fetch", url=url)

    def parse_fetch(self, response: httpx.Response) -> str:
        data = _json_object(response, "fetch")
        return FetchResponse.model_validate(data, strict=True).content
