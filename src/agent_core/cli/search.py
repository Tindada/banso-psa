import argparse
import os
import sys

from agent_core.agent import Agent
from agent_core.config import AgentConfig
from agent_core.context.builder import SYSTEM_PROMPT, SimpleContextBuilder
from agent_core.executor import Executor
from agent_core.llm.client import LLMClient

from .common import parser_for, print_step, print_summary, run_cli

SEARCH_PROMPT = """Use these Python functions inside exec:
- await search(query, count=10) returns a list of dicts with title, url, snippet, summary, date, authority and rerank_score. Count is 1–50.
- await fetch(url) returns the page as a Markdown string.
Keep pages in variables across calls. Use print() for relevant excerpts and source URLs.
Cite sources in your final answer."""


async def _run_cli(args: argparse.Namespace) -> int:
    try:
        import httpx
        from agent_core.plugins.code.provider import CodeToolProvider
        from agent_core.plugins.code.runtime import MontyRuntime
        from agent_core.plugins.code.sdk.deepseek import DeepSeekSDK
    except ModuleNotFoundError as exc:
        if exc.name not in {"pydantic_monty", "httpx"}:
            raise
        print("Search tools require: uv sync --extra search", file=sys.stderr)
        return 2

    try:
        cfg = AgentConfig.from_env(model=args.model)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key and cfg.model.startswith("deepseek/") and not cfg.api_base:
        key = cfg.api_key
    if not key:
        print("Set DEEPSEEK_API_KEY for web search.", file=sys.stderr)
        return 2

    llm = LLMClient(model=cfg.model, api_key=cfg.api_key, api_base=cfg.api_base)
    async with httpx.AsyncClient() as client:
        sdk = DeepSeekSDK(client, key)
        async with MontyRuntime.open({"search": sdk.search, "fetch": sdk.fetch}) as runtime:
            agent = Agent(
                executor=Executor([CodeToolProvider(runtime)]),
                context_builder=SimpleContextBuilder(system_prompt=f"{SYSTEM_PROMPT}\n{SEARCH_PROMPT}"),
                llm=llm,
                max_steps=args.max_steps,
                on_step=print_step,
            )
            summary = await agent.run(task=args.task)
    return print_summary(summary)


def main() -> None:
    run_cli(parser_for("search-agent", "Search the web with Python in Monty."), _run_cli)


if __name__ == "__main__":
    main()
