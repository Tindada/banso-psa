# Agent Core

A Python agent loop with pluggable tools. Run a web search with Python in Monty or control Chrome with Playwright.

## Quick start

Install Python 3.12+ and [uv](https://docs.astral.sh/uv/). Copy [`.env.example`](.env.example) to `.env` and set `LLM_MODEL` and `LLM_API_KEY` for a model that supports tool calls.

### Search the web

Set `DEEPSEEK_API_KEY` for search and fetch. If you use a `deepseek/` model without a custom `LLM_API_BASE`, the CLI can reuse `LLM_API_KEY`.

```bash
uv run --extra search search-agent "Find the DeepSearchQA dataset size and cite the source"
```

### Use a browser

Install Chrome and Node.js with `npx`.

```bash
uv run --extra browser browser-agent "Find the top story and its link" \
  --url https://news.ycombinator.com --headless
```

Both commands accept `--model` and `--max-steps`. Set `LLM_API_BASE` in `.env` for a custom model endpoint. Use `--help` for all options.

## DeepSearchQA

Results on 100 questions with DeepSeek-V4.1-Flash-1214. Changes are relative to Web Baseline.

| Version | F1 | Fully correct | Cached input / question | Uncached input / question | Total tokens / question |
| --- | ---: | ---: | ---: | ---: | ---: |
| Web Baseline | 88.99% | 75% | 1,111,615 | 56,453 | 1,177,989 |
| SAC `759bfd9` (uncapped) | 92.60% (+3.61 pp) | 84% (+9.00 pp) | 498,424 (-55.16%) | 29,128 (-48.40%) | 537,119 (-54.40%) |

### Run the benchmark

Use a prepared selection from banso-dsh. The batch reads the answer hash from `source.json` and sends only the question to each fresh agent. Answering and judging incur API charges.

```bash
eval_dir=../dsh/banso-dsh/evaluation
run="$PWD/runs/deepsearchqa/sac_10_001"
uv run --extra search python -m evaluation.batch \
  --input "$eval_dir/data/deepsearchqa/derived/cases_10.jsonl" --output "$run"
```

Add `--resume` to continue an interrupted batch with the same inputs, model and step limit. Recorded failures are kept. Each row in `results.jsonl` links to a run under `traces/`. After the batch finishes, run the existing judge and scorer from the same shell.

```bash
(
  cd "$eval_dir" &&
  uv run python -m banso_eval.deepsearchqa.judge --run "$run" --output flash_001 &&
  uv run python -m banso_eval.deepsearchqa.score --run "$run" --judge flash_001
)
```

## Architecture

The [CLI](src/agent_core/cli) opens the resources for one run and connects the model, agent and tool providers. Install the core alone with `uv sync`.

- [Agent](src/agent_core/agent.py) calls the model until it replies without tool calls or reaches the step limit.
- [Executor](src/agent_core/executor.py) routes tool calls by name and runs them in order.
- [SimpleContextBuilder](src/agent_core/context/builder.py) includes the full conversation and tool results in the next model request.
- [TraceRun](src/agent_core/trace/recorder.py) records each step and the final outcome.

## Tool providers

### Search as Code

The [search CLI](src/agent_core/cli/search.py) exposes a single tool, `exec(code)`. Each run gets a fresh Monty Python session. Variables persist across calls, so the model can fetch a page once and print selected passages over several turns.

| Inside `exec` | Behavior |
| --- | --- |
| `await search(query, count=10)` | Returns search results with titles, URLs, summaries and scores. |
| `await fetch(url)` | Returns the page body as Markdown. |
| `await get(url)` | Downloads up to 5 MB from an HTTP(S) URL. Returns the final URL, status, lowercase headers and body bytes in `content`. |
| `await read_excel(content)` | Reads XLSX bytes from `response["content"]` or a file. Returns a dictionary of sheet names to rows, including headers. |
| `await read_pdf(content)` | Extracts text from PDF bytes in page order. Pages without extractable text return `""`. No OCR. |
| `open()` and `pathlib.Path` | Read and write files in a private 50 MB in-memory filesystem for this run. |
| `print(value)` | Sends standard output to the model. Long output is truncated while the original variables remain intact. |

`read_excel()` and `read_pdf()` each parse one file at a time per run in a separate process. Both raise on invalid files or limits (5 MB input, 8 MB JSON output, 10 seconds per parse). Workbooks are limited to 50 MB declared uncompressed size and 100,000 cells across sheets. PDFs must be unencrypted and have at most 500 pages.

`get()` uses `HTTP_PROXY` or `HTTPS_PROXY` according to the URL scheme at each hop. It connects directly if the corresponding variable is unset. It ignores `NO_PROXY` and `ALL_PROXY`. Local and private addresses are reachable when the host or proxy allows them.

The [DeepSeek SDK](src/agent_core/plugins/code/sdk/deepseek.py) sends queries and URLs to DeepSeek. The CLI's model cost estimate excludes search and fetch charges.

To run your own functions in Monty, run `uv sync --extra code` and pass a mapping of names to callables to [`MontyRuntime.open()`](src/agent_core/plugins/code/runtime.py). Keep the session open for the duration of `Agent.run()`.

### Browser

The [browser CLI](src/agent_core/cli/browser.py) starts Playwright MCP. The model receives `--url` as part of the task, navigates with `goto` and reads the page with `observe`. It uses element references from the latest snapshot to interact with the page. Omit `--headless` to watch the browser.

### Custom tools

Implement [`ToolProvider`](src/agent_core/tools.py) and register the instance with `Executor([provider])`.

- `tools()` returns model-facing schemas with unique names. Use `tool_schema()` to build a schema from a Pydantic model.
- `async execute(call)` returns a `ToolResult` with the original call ID and tool name. Return `ok=False` for a recoverable error so the batch can continue. Raise an exception to end the run.

## Traces

Each run writes two files under `runs/<run_id>/`.

- `summary.json` contains the status, answer or error, duration, token usage and estimated model cost.
- `trajectory.jsonl` contains one record per step. Match tool calls to results by ID to inspect generated code, printed output or page snapshots.

## Tests

Run `uv run pytest` for the core or `uv run --all-extras pytest` for the full suite.
