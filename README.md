# Agent Core

Run a web search in a persistent Python sandbox or control Chrome with Playwright. Use a single command, an interactive chat or the Python API.

## Quick start

Install Python 3.12+ and [uv](https://docs.astral.sh/uv/). Copy [`.env.example`](.env.example) to `.env` and set `LLM_MODEL` and `LLM_API_KEY` for a model that supports tool calls. Set `LLM_API_BASE` for a custom endpoint.

### Search

Set `DEEPSEEK_API_KEY` for search and fetch. A `deepseek/` model using the default endpoint can reuse `LLM_API_KEY`. Search and fetch charges are separate from the displayed model cost.

```bash
uv run --extra search search-agent "Find the DeepSearchQA dataset size and cite the source"
```

### Browser

Install Chrome and Node.js with `npx`. Omit `--headless` to watch the browser.

```bash
uv run --extra browser browser-agent "Find the top story and its link" \
  --url https://news.ycombinator.com --headless
```

Both commands accept `--model` and `--max-steps` (default 20).

### Interactive chat

```bash
uv run --extra search agent-chat
uv run --extra browser agent-chat browser --url https://news.ycombinator.com --headless
```

Each turn gets its own `--max-steps` budget. Chat keeps tool state and history until you enter `/exit` or press Ctrl+D. It hides step details. All three CLI commands save traces to `runs/cli/<session_id>/events.jsonl` under the working directory.

## DeepSearchQA

Search as Code (SAC) answered the same 100 questions as Web Baseline. Changes are relative to Web Baseline.

| Version | F1 | Fully correct | Cached input / question | Uncached input / question | Total tokens / question |
| --- | ---: | ---: | ---: | ---: | ---: |
| Web Baseline | 88.99% | 75% | 1,111,615 | 56,453 | 1,177,989 |
| SAC `887b438` | **93.58%** (+4.59 pp) | **84%** (+9 pp) | 554,486 (-50.12%) | 27,296 (-51.65%) | 590,885 (-49.84%) |

See [benchmark details](evaluation/deepsearchqa.md) for the previous SAC run, retry settings and reproduction steps.

## Multi-turn Python API

Run `uv sync --extra search`, then reuse the same agent and session for each turn.

```python
import asyncio

from agent_app.presets import open_search_session
from agent_core.config import AgentConfig


async def main():
    async with open_search_session(AgentConfig.from_env()) as (agent, session):
        first = await agent.run("Store [3, 5, 7] in a Python variable named data.", session)
        if first.status == "completed":
            result = await agent.run("Compute the mean of data.", session)
            print(result.final_answer or result.error)


asyncio.run(main())
```

For browser tasks, use `open_browser_session(config, url=..., headless=True)` from [the same module](src/agent_app/presets.py). Open a new session for each independent conversation.

## Reference

- [Tools and traces](docs/tools-and-traces.md) covers the sandbox, network access, custom tools and event replay. Keep traces private because they contain prompts and tool output.
- Run `uv run pytest` for core tests or `uv run --all-extras pytest` for the full suite.
