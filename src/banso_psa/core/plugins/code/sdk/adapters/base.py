"""Contracts for buffered, replayable web requests and normalized results."""

from typing import NotRequired, Protocol, TypedDict

import httpx


class SearchResult(TypedDict):
    title: str
    url: str
    snippet: str
    summary: NotRequired[str]
    content: NotRequired[str]
    site_name: NotRequired[str | None]
    site_icon: NotRequired[str | None]
    date: NotRequired[str | None]
    authority: NotRequired[int]
    rerank_score: NotRequired[float]


class SearchAdapter(Protocol):
    def build_search(self, query: str, count: int) -> httpx.Request: ...
    def parse_search(self, response: httpx.Response) -> list[SearchResult]: ...


class FetchAdapter(Protocol):
    def build_fetch(self, url: str) -> httpx.Request: ...
    def parse_fetch(self, response: httpx.Response) -> str: ...
