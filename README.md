# Banso PSA

Banso PSA (Programmatic Search Agent) writes and runs Python code in a persistent sandbox to search the web and analyze results. It can also control Chrome with Playwright. Use a single command, an interactive chat or the Python API.

## Quick start

Install Python 3.12+ and [uv](https://docs.astral.sh/uv/). Choose a model that supports tool calls. Web search and fetch require a DeepSeek key and are billed separately. If you use a `deepseek/` model at the default endpoint, you can reuse its key.

### Web app

Run this command from the project root.

```bash
uv run --extra web --extra search agent-web
```

Your browser opens [http://127.0.0.1:8000](http://127.0.0.1:8000). Open **Settings** at the bottom of the sidebar, enter your model and keys, then click **Save** and start a new chat.

Keep the server local. It has no login and stores keys in plaintext in `data/settings/local.json`. Restarting preserves chat history but resets the Python sandbox.

Use `--no-open` to skip opening the browser, `--port 8080` to change the port, or `--reload` to restart on Python edits without opening another tab.

### CLI and evaluation

Copy [`.env.example`](.env.example) to `.env`. Set `LLM_MODEL` and `LLM_API_KEY`, plus `LLM_API_BASE` for a custom endpoint. Set `DEEPSEEK_API_KEY` if search needs a separate key.

See [CLI commands](docs/cli.md) for single tasks and interactive chat.

## DeepSearchQA

Banso PSA used the Search as Code preset to answer the same 100 questions as Web Baseline. Changes are relative to Web Baseline.

| Version | F1 | Fully correct | Cached input / question | Uncached input / question | Total tokens / question |
| --- | ---: | ---: | ---: | ---: | ---: |
| Web Baseline | 88.99% | 75% | 1,111,615 | 56,453 | 1,177,989 |
| Banso PSA `887b438` | **93.58%** (+4.59 pp) | **84%** (+9 pp) | 554,486 (-50.12%) | 27,296 (-51.65%) | 590,885 (-49.84%) |

See [benchmark details](evaluation/deepsearchqa.md) for the previous run, retry settings and reproduction steps.

## Multi-turn Python API

Run `uv sync --extra search`, then reuse the same agent and session for each turn.

```python
import asyncio

from banso_psa.app.env import load_search_config
from banso_psa.app.presets import open_search_agent
from banso_psa.core.trace import TraceSession


async def main():
    async with open_search_agent(load_search_config()) as agent:
        session = TraceSession.create()
        first = await agent.run("Store [3, 5, 7] in a Python variable named data.", session)
        if first.status == "completed":
            result = await agent.run("Compute the mean of data.", session)
            print(result.final_answer or result.error)


asyncio.run(main())
```

For browser tasks, import `load_llm_config` from `banso_psa.app.env` and use `open_browser_agent(load_llm_config(), headless=True)` from [the same module](src/banso_psa/app/presets.py) and include any starting URL in the first task. Use a fresh agent and trace for each independent conversation. To continue a saved search conversation, see [Resuming a trace](docs/tools-and-traces.md#resuming-a-trace).

## Reference

- [Tools and traces](docs/tools-and-traces.md) covers the sandbox, network access, custom tools and event replay.
- Run only one server process per trace directory. Keep `runs/web/<session_id>/events.jsonl` private because it contains prompts and tool output.
- Run `uv run pytest` for core tests or `uv run --all-extras pytest` for the full suite.
