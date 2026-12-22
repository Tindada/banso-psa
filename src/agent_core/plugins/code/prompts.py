SEARCH_PROMPT = '''The following SDK functions are already defined inside exec.
Call them directly without imports.
SearchResult describes a plain dictionary. Access fields with result["title"].

```python
class SearchResult(TypedDict):
    title: str
    url: str
    snippet: str        # Short excerpt, typically 100–200 characters
    summary: str        # Longer summary, typically 600–800 characters
    content: str        # Empty. Use fetch(url) for the page content.
    site_name: str | None
    site_icon: str | None
    date: str | None    # Publication time in UTC (RFC 3339)
    authority: int      # 0–4, -1 if unknown, >= 3 highly authoritative
    rerank_score: float # 0–3, >= 1.5 indicates a high-quality result


async def search(query: str, count: int = 10) -> list[SearchResult]:
    """Search the web. Returns an empty list if no results match.
    query: Supports site:, -site: and quoted phrases.
    count: Number of results to request, between 1 and 50.
    """
    ...

async def fetch(url: str) -> str:
    """Fetch an HTTP(S) URL and return its content as Markdown."""
    ...
```

Use asyncio.gather() for independent requests. Up to 8 SDK requests can run concurrently.
SDK calls may raise exceptions. Handle them within each coroutine.

Cite sources in your final answer.'''
