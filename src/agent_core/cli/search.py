import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path

from agent_core.agent import Agent
from agent_core.config import AgentConfig
from agent_core.context.builder import SYSTEM_PROMPT, SimpleContextBuilder
from agent_core.executor import Executor
from agent_core.llm.client import LLMClient
from agent_core.models import RunSummary, StepRecord

from .common import parser_for, print_step, print_summary, run_cli

SEARCH_PROMPT = """Use these Python functions inside exec:
- await search(query, count=10) returns a list of dicts with title, url, snippet, summary, date, authority and rerank_score. Count is 1–50.
- await fetch(url) returns the page as a Markdown string.
Use asyncio.gather() for independent requests to avoid sequential timeouts. Handle exceptions in each coroutine.
Keep pages in variables across calls. Use print() for relevant excerpts and source URLs.
Cite sources in your final answer."""


async def run_search(
    task: str,
    config: AgentConfig,
    max_steps: int,
    *,
    runs_dir: str | Path = "runs",
    on_step: Callable[[StepRecord], None] | None = None,
) -> RunSummary:
    import httpx
    from agent_core.plugins.code.provider import CodeToolProvider
    from agent_core.plugins.code.runtime import MontyRuntime
    from agent_core.plugins.code.sdk.deepseek import DeepSeekSDK

    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key and config.model.startswith("deepseek/") and not config.api_base:
        key = config.api_key
    if not key:
        raise ValueError("Set DEEPSEEK_API_KEY for web search.")

    llm = LLMClient(model=config.model, api_key=config.api_key, api_base=config.api_base)
    async with httpx.AsyncClient() as client:
        sdk = DeepSeekSDK(client, key)
        async with MontyRuntime.open({"search": sdk.search, "fetch": sdk.fetch}) as runtime:
            agent = Agent(
                executor=Executor([CodeToolProvider(runtime)]),
                context_builder=SimpleContextBuilder(system_prompt=f"{SYSTEM_PROMPT}\n{SEARCH_PROMPT}"),
                llm=llm,
                max_steps=max_steps,
                runs_dir=runs_dir,
                on_step=on_step,
            )
            return await agent.run(task=task)


async def _run_cli(args: argparse.Namespace) -> int:
    try:
        cfg = AgentConfig.from_env(model=args.model)
        summary = await run_search(args.task, cfg, args.max_steps, on_step=print_step)
    except ModuleNotFoundError as exc:
        if exc.name not in {"pydantic_monty", "httpx"}:
            raise
        print("Search tools require: uv sync --extra search", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    return print_summary(summary)


def main() -> None:
    run_cli(parser_for("search-agent", "Search the web with Python in Monty."), _run_cli)


if __name__ == "__main__":
    main()
