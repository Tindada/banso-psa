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
