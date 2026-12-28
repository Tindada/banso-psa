from .runtime import EXEC_TIMEOUT, MAX_FILE_BYTES, MAX_OUTPUT, SDK_TIMEOUT

ENVIRONMENT = """You have access to a persistent Python environment through exec(code).

Each exec call continues in the same Python workspace. A function defined in one call can operate on data collected in earlier calls.

Within a single execution, your code can search the web, select URLs from the results, fetch those pages, and process their contents.

The Python workspace is separate from your conversation context. For example, you can store an entire document in Python, print a few passages, and still have the full document available for later queries."""

SDK_REFERENCE = '''The following SDK functions are already defined in the Python environment and can be called directly without imports.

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

class HttpResponse(TypedDict):
    url: str             # Final URL after redirects
    status: int          # Check for HTTP errors, including 403 and 404
    headers: dict[str, str]  # Lowercase keys
    content: bytes

async def get(url: str) -> HttpResponse:
    """Download up to 5 MB from an HTTP(S) URL, including raw HTML and binary files.
    Decode text with response["content"].decode("utf-8", errors="replace").
    """
    ...

async def read_excel(content: bytes) -> dict[str, list[list[str | int | float | bool | None]]]:
    """Parse XLSX bytes from get(url) or a file. Maps sheet names to rows, including headers.
    Empty cells are None. Dates and times are ISO strings. Formulas use cached values or None.
    Raises on invalid files or limits (5 MB input, 50 MB unpacked, 100,000 cells, 8 MB result,
    10 seconds per parse). One workbook is parsed at a time.
    """
    ...

async def read_pdf(content: bytes) -> list[str]:
    """Extract text from PDF bytes, one string per page. pages[0] is the first page.
    No OCR. Images are skipped and pages without extractable text return "".
    Raises on invalid or encrypted files or limits (5 MB input, 500 pages, 8 MB result,
    10 seconds per parse). One PDF is parsed at a time.
    """
    ...
```'''

SDK_CONSTRAINTS = """Independent SDK calls can run concurrently using asyncio.gather().
search() and fetch() share a limit of 8 concurrent requests. get() has a separate limit of 8.
asyncio.gather() does not support keyword arguments, including return_exceptions.
SDK calls may raise exceptions. Each coroutine can catch its own exceptions.

Cite sources in your final answer."""

SEARCH_PROMPT = "\n\n".join((ENVIRONMENT, SDK_REFERENCE, SDK_CONSTRAINTS))

EXEC_DESCRIPTION = (
    "Execute Python code in Monty, which implements a subset of Python and its standard library. "
    "Variables, functions, and files persist across calls within this session. "
    "The private in-memory filesystem supports open() and pathlib.Path, "
    f"has a capacity of {MAX_FILE_BYTES // 1_000_000} MB, and starts in /.\n\n"
    f"Printed output is returned to the conversation and truncated at {MAX_OUTPUT:,} characters per call. "
    "Expression results are ignored. Execution errors are reported.\n\n"
    "Top-level await and asyncio.gather() are supported. "
    "Network access is only available through the provided SDK. "
    f"Async SDK calls share a {SDK_TIMEOUT}-second deadline from the start of each exec. "
    "Exceeding it raises TimeoutError and preserves session state. "
    f"Each exec has a hard timeout of {EXEC_TIMEOUT} seconds."
)
