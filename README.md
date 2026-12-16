# browser-agent

A text-only browser agent for the command line. Give it a task in plain language and an optional starting URL. It reads accessibility snapshots, interacts with the page through Playwright MCP, and returns an answer with a trace you can inspect.

## Quick Start

You'll need Python 3.12+, uv, Node.js with `npx`, and access to a model that supports tool calling.

```bash
uv sync
cp .env.example .env
```

Set `LLM_MODEL` and `LLM_API_KEY` in `.env`. For a custom endpoint, also set `LLM_API_BASE`.

Try a read-only task in a visible browser.

```bash
uv run browser-agent "Find the title and link of the top story on Hacker News" \
  --url https://news.ycombinator.com
```

## Architecture

[BrowserAgent](src/browser_agent/core/agent.py) coordinates each step. The model uses the current page and prior actions to decide what to do next.

```text
Current page ──┐
               ├──▶ ContextBuilder ──▶ LLMClient ──▶ Executor ──▶ Browser or final answer
Run history ───┘
```

- [Browser](src/browser_agent/browser/) reads the page and performs actions through Playwright MCP.
- [TraceRun](src/browser_agent/trace/recorder.py) keeps the run history and writes it to disk.
- [ContextBuilder](src/browser_agent/context/builder.py) turns the task, history, and current page into model messages.
- [LLMClient](src/browser_agent/llm/client.py) sends messages and tool definitions to the model through LiteLLM.
- [Executor](src/browser_agent/core/executor.py) runs the requested actions and handles the model's final answer.

## Usage

```bash
uv run browser-agent "TASK" [--url URL] [--model MODEL] [--max-steps N] [--headless]
```

| Option | Purpose |
| --- | --- |
| `--url` | Open a page before the first step. |
| `--model` | Override `LLM_MODEL` for this run. |
| `--max-steps` | Limit the run to a positive number of steps. Defaults to 20. |
| `--headless` | Run without a visible browser window. |

The CLI prints each step, the final status, and the trace directory. A `completed` run means the agent returned an answer, which may explain why it could not finish the task.

Each run creates two files under `runs/<run_id>/`.

- `summary.json` contains the status, answer or error, duration, token usage, and estimated cost.
- `trajectory.jsonl` contains one record per step, including the page snapshot, tool calls, and results.

Exit codes are `0` for completion, `1` for failure or the step limit, `2` for argument or configuration errors, and `130` for interruption.
