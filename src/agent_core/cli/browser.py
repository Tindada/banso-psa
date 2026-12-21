from __future__ import annotations

import argparse
import sys

from agent_core.agent import Agent
from agent_core.config import AgentConfig
from agent_core.context.builder import SYSTEM_PROMPT, SimpleContextBuilder
from agent_core.executor import Executor
from agent_core.llm.client import LLMClient

from .common import parser_for, print_step, print_summary, run_cli

BROWSER_PROMPT = """If a starting URL is provided, navigate to it first.
Use observe() to inspect the page.
Only use element refs from the latest snapshot."""


async def _run_cli(args: argparse.Namespace) -> int:
    try:
        from agent_core.plugins.browser.mcp_backend import PlaywrightMCPBackend
    except ModuleNotFoundError as exc:
        if exc.name != "mcp":
            raise
        print("Browser tools require MCP. Run: uv sync --extra browser", file=sys.stderr)
        return 2

    try:
        cfg = AgentConfig.from_env(model=args.model)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    llm = LLMClient(model=cfg.model, api_key=cfg.api_key, api_base=cfg.api_base)

    print(f"Starting browser ({'headless' if args.headless else 'headed'})...", flush=True)
    async with PlaywrightMCPBackend(headless=args.headless) as browser:
        agent = Agent(
            executor=Executor([browser]),
            context_builder=SimpleContextBuilder(
                system_prompt=f"{SYSTEM_PROMPT}\n{BROWSER_PROMPT}",
                user_context=f"Starting URL: {args.url}" if args.url else "",
            ),
            llm=llm,
            max_steps=args.max_steps,
            on_step=print_step,
        )
        summary = await agent.run(task=args.task)

    return print_summary(summary)


def main() -> None:
    parser = parser_for("browser-agent", "Browser Agent powered by Playwright MCP and LiteLLM.")
    parser.add_argument("--url", help="Ask the model to navigate to this URL first.")
    parser.add_argument("--headless", action="store_true", help="Run browser in headless mode.")
    run_cli(parser, _run_cli)


if __name__ == "__main__":
    main()
