# browser-agent

Minimal pure-text Browser Agent built on Python (`uv`), `@playwright/mcp`, and `LiteLLM`.

## Quick Start

1. Configure your model and API key in `.env`:
   ```bash
   cp .env.example .env
   # Set LLM_MODEL, LLM_API_KEY (and optional LLM_API_BASE)
   ```

2. Install dependencies:
   ```bash
   uv sync
   ```

3. Run a task:
   ```bash
   uv run browser-agent "Find the #1 post title and link on Hacker News" --url https://news.ycombinator.com
   ```

## Execution model

- The browser backend exposes seven tools, observes the page, and executes one browser call at a time.
- The executor adds `done` and runs calls in order. Only non-submitting form inputs can continue a batch on an unchanged page. Other actions require a fresh observation.
- The agent records batch results before handling `continue`, `done`, or a fatal `error`. A fatal error preserves earlier results in that batch. Cancellation can interrupt a batch before it returns.
- `TraceRun` commits each step to history and `trajectory.jsonl` on exit. The next decision uses committed history and a fresh observation. Usage totals come from history. The agent explicitly records the final answer or step limit before the run writes `summary.json`.

## Run status

The model calls `done(answer=...)` to submit its final response, including an explanation if blocked. A `completed` run means the agent returned an answer. The caller decides whether it meets the task.

The CLI exits with 0 for `completed`, 1 for `failed` or `max_steps`, 2 for configuration or argument errors, and 130 for interruption.
