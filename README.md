# Banso PSA

Banso PSA (Programmatic Search Agent) writes Python to call search tools and process their results in a persistent sandbox. In the example below, the model writes code to extract revenue figures from a web page and receives only the three matching lines.

![Python calls search() and fetch(), filters the page for revenue figures, and prints three lines for the model.](docs/search-as-code.gif)

On the same [100 DeepSearchQA questions](#deepsearchqa), Banso PSA scored **93.58% F1** vs. **88.99%** for Web Baseline and used **about 50% fewer tokens per question**.

## Quick start

Use the web app, CLI or [Python API](#multi-turn-python-api). [Browser automation with Playwright](docs/cli.md) is still under development.

Install Python 3.12+ and [uv](https://docs.astral.sh/uv/). Choose a model that supports tool calls. Web search and fetch require a DeepSeek key and are billed separately. If you use a `deepseek/` model at the default endpoint, you can reuse its key.

### Web app

Run this command from the project root.

```bash
uv run --extra web --extra search agent-web
```

Your browser opens [http://127.0.0.1:8000](http://127.0.0.1:8000). Open **Settings** at the bottom of the sidebar, enter your model and keys, then click **Save** and start a new chat.

![Banso PSA home screen with a new chat asking about Lumen’s quarterly revenue.](docs/web-app.png)

Keep the server local. It has no login and stores keys in plaintext in `data/settings/local.json`. See [Security and privacy](#security-and-privacy) before running tasks.

Use `--no-open` to skip opening the browser, `--port 8080` to change the port, or `--reload` to restart on Python edits without opening another tab.

### CLI and evaluation

Copy [`.env.example`](.env.example) to `.env`. Set `LLM_MODEL` and `LLM_API_KEY`, plus `LLM_API_BASE` for a custom endpoint. Set `DEEPSEEK_API_KEY` if search needs a separate key.

See [CLI commands](docs/cli.md) for single tasks and interactive chat.

## DeepSearchQA

Both systems answered the same 100 questions. Changes are relative to Web Baseline.

| Version | F1 | Fully correct | Cached input tokens / question | Uncached input tokens / question |
| --- | ---: | ---: | ---: | ---: |
| Web Baseline | 88.99% | 75% | 1,111,615 | 56,453 |
| Banso PSA `887b438` | **93.58%** (+4.59 pp) | **84%** (+9 pp) | 554,486 (-50.12%) | 27,296 (-51.65%) |

See [benchmark details](evaluation/deepsearchqa.md) for output and total token counts, the previous run, retry settings and reproduction steps.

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

For browser tasks, import `load_llm_config` from `banso_psa.app.env` and `open_browser_agent` from [`banso_psa.app.presets`](src/banso_psa/app/presets.py). Call `open_browser_agent(load_llm_config(), headless=True)` and include any starting URL in the first task.

Use a fresh agent and trace for each independent conversation. See [Tools and traces](docs/tools-and-traces.md) for sandbox behavior, network access, custom tools and how to [resume a saved search conversation](docs/tools-and-traces.md#resuming-a-trace).

## Security and privacy

- Keep the web app on `127.0.0.1` and protect `.env` and `data/settings/`.
- The sandbox’s `get()` can reach local and private services. Restrict network access as needed.
- Untrusted pages can mislead the agent. Use a low-privilege browser account.
- Model providers receive prompts and tool results. DeepSeek receives search queries and `fetch()` URLs. Review `runs/` and `.playwright-mcp/` for sensitive data before sharing.

## References

- Perplexity’s [Search as Code](https://www.perplexity.ai/hub/blog/rethinking-search-as-code-generation) describes how models can write code to tailor a search strategy to each question.
- The [Web Baseline in banso-dsh](https://github.com/Tindada/banso-dsh/tree/dev/evaluation/bundles/web-baseline) uses the native `web_search` and `web_fetch` tools from [DeepSeek Harness (DSH)](https://github.com/deepseek-ai/deepseek-harness).

## License

Banso PSA is licensed under the [MIT License](LICENSE).
