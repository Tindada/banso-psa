# browser-agent

Minimal pure-text Browser Agent built on Python (`uv`), `@playwright/mcp`, and `LiteLLM` (default: DeepSeek).

## Quick Start

1. Configure your API key:
   ```bash
   cp .env.example .env
   # Fill in DEEPSEEK_API_KEY
   ```

2. Install dependencies:
   ```bash
   uv sync
   ```

3. Run a task:
   ```bash
   uv run browser-agent "Find the #1 post title and link on Hacker News" --url https://news.ycombinator.com
   ```
