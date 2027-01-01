# Tools and traces

## Tool providers

### Search as Code

The [search CLI](../src/banso_psa/app/cli/search.py) exposes a single tool, `exec(code)`. Each conversation gets a fresh Monty Python session. Variables persist across calls, so the model can fetch a page once and print selected passages over several turns.

| Inside `exec` | Behavior |
| --- | --- |
| `await search(query, count=10)` | Returns search results with titles, URLs, summaries and scores. |
| `await fetch(url)` | Returns the page body as Markdown. |
| `await get(url)` | Downloads up to 5 MB from an HTTP(S) URL. Returns the final URL, status, lowercase headers and body bytes in `content`. |
| `await read_excel(content)` | Reads XLSX bytes from `response["content"]` or a file. Returns a dictionary of sheet names to rows, including headers. |
| `await read_pdf(content)` | Extracts text from PDF bytes in page order. Pages without extractable text return `""`. No OCR. |
| `open()` and `pathlib.Path` | Read and write files in a private 50 MB in-memory filesystem for this session. |
| `print(value)` | Sends standard output to the model. Long output is truncated while the original variables remain intact. |

Inside `exec`, `import html` provides `escape` and `unescape`. `urllib.parse` provides `quote`, `quote_plus`, `unquote`, `unquote_plus`, `urlencode`, `urljoin`, `urlparse`, `urlsplit`, `parse_qs` and `parse_qsl`. Parsed URLs retain tuple fields such as `.netloc`, `.path` and `.query`. Derived properties and methods such as `.hostname` and `.geturl()` are unavailable. The sandbox does not expose `urllib.request`.

These [host functions](../src/banso_psa/core/plugins/code/external_modules.py) share Monty's 10,000-suspension budget per session with SDK calls, filesystem operations and other host interactions. Each host function call counts toward the limit, including calls inside loops. The helpers do not appear in `sdk_calls`.

`read_excel()` and `read_pdf()` each parse one file at a time per session in a separate process. Both raise on invalid files or limits (5 MB input, 8 MB JSON output, 10 seconds per parse). Workbooks are limited to 50 MB declared uncompressed size and 100,000 cells across sheets. PDFs must be unencrypted and have at most 500 pages.

`get()` uses `HTTP_PROXY` or `HTTPS_PROXY` according to the URL scheme at each hop. It connects directly if the corresponding variable is unset. It ignores `NO_PROXY` and `ALL_PROXY`. Local and private addresses are reachable when the host or proxy allows them.

To run your own functions in Monty, run `uv sync --extra code` and pass a mapping of names to callables to [`MontyRuntime.open()`](../src/banso_psa/core/plugins/code/runtime.py). Keep the session open across all calls to `Agent.run()`.

#### Web adapters

`search()` and `fetch()` share a limit of eight concurrent requests. The CLI cost estimate excludes both tools.

To add a provider, implement [SearchAdapter or FetchAdapter](../src/banso_psa/core/plugins/code/sdk/adapters/base.py) and [register it](../src/banso_psa/core/plugins/code/sdk/adapters/__init__.py).

### Browser

The [browser CLI](../src/banso_psa/app/cli/browser.py) starts Playwright MCP with an isolated profile. Cookies and local storage persist across turns until the browser closes. Each session writes snapshots to a separate directory under `.playwright-mcp/`. Both `browser-agent` and `agent-chat browser` append `--url` to the first task, so the trace includes the starting URL. The model navigates with `goto` and reads the page with `observe`. It uses element references from the latest snapshot to interact with the page. Omit `--headless` to watch the browser.

### Custom tools

Implement [`ToolProvider`](../src/banso_psa/core/tools.py) and register the instance with `Executor([provider])`.

- `tools()` returns model-facing schemas with unique names. Use `tool_schema()` to build a schema from a Pydantic model.
- `async execute(call)` returns a `ToolResult` with the original call ID and tool name. Return `ok=False` for a recoverable error so the batch can continue. Raise an exception to end the run.

## Traces

The web app writes to `runs/web/<session_id>/events.jsonl`. Run only one server process per trace directory.

The CLI writes to `runs/cli/<session_id>/events.jsonl`. The Python API defaults to `runs/<session_id>/events.jsonl`. DeepSearchQA writes to `<output>/traces/<session_id>/events.jsonl`. Each run shares one `run_id` across its events, in order.

1. A `user` event with `source="user"` stores the task. An optional `user` event with `source="app"` immediately before it stores a resume notice. Older events without a source default to `"user"`.
2. `run_started` records the model.
3. Each `step` captures a model reply, calls, corresponding results, usage and any fatal error.
4. `run_finished` records the delivered answer and outcome. A cancellation records an interrupted run and propagates to the caller.

Each step takes a deep snapshot at commit time. `session.history` returns a tuple of shared, frozen events. `on_step` receives the same committed record as `session.history`. Callbacks and custom context builders must treat nested `arguments` and `meta` dictionaries as read-only.

Use `read_events(session.path)` from `banso_psa.core.trace` for offline analysis. Use the same context builder configuration to rebuild model messages. For per-run totals, pass the events and the corresponding `RunFinished` to [`run_stats`](../src/banso_psa/app/stats.py). A run missing its terminal event is incomplete. Reading a trace never re-executes tools or restores live browser pages or Python variables. Treat logs as sensitive data because they include prompts and tool output.

### Resuming a trace

Use `TraceSession.create(base_dir)` for a new conversation. To continue an existing search conversation, pass its directory to `TraceSession.load()` after the previous writer has closed.

```python
from banso_psa.app.env import load_search_config
from banso_psa.app.presets import open_search_agent
from banso_psa.core.trace import TraceSession

session = TraceSession.load(session_dir)
async with open_search_agent(load_search_config()) as agent:
    result = await agent.run("Continue the analysis.", session)
```

Each search agent starts a fresh Python sandbox. Restarting the web server preserves chat history but resets the sandbox, including variables and in-memory files.

If the agent’s first task uses a nonempty history, the agent records a reset notice with the same `run_id` as the task. The model receives the notice as a separate user message. Later turns replay it in place. Opening the trace alone writes nothing.

Loading keeps runs with a `run_finished` event, including interrupted runs. It skips unfinished runs and leaves their records on disk. New events append to the same `events.jsonl`. A missing file, invalid event or missing final newline raises an error.
