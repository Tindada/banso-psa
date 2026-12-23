from __future__ import annotations

import argparse
import sys
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from agent_core.agent import DEFAULT_MAX_STEPS, Agent
from agent_core.config import AgentConfig
from agent_core.context.builder import SYSTEM_PROMPT, SimpleContextBuilder
from agent_core.executor import Executor
from agent_core.llm.client import LLMClient
from agent_core.models import StepRecord
from agent_core.summary import summarize
from agent_core.trace import TraceSession

from .common import parser_for, print_step, print_summary, run_cli

BROWSER_PROMPT = """Navigate to the starting URL only on the first turn, if provided.
On follow-up requests, observe the current page before interacting.
Use observe() to inspect the page.
Only use element refs from the latest snapshot."""


@asynccontextmanager
async def create_browser_session(
    config: AgentConfig,
    max_steps: int = DEFAULT_MAX_STEPS,
    *,
    url: str | None = None,
    headless: bool = False,
    runs_dir: str | Path = "runs",
    on_step: Callable[[StepRecord], None] | None = None,
) -> AsyncGenerator[tuple[Agent, TraceSession], None]:
    from agent_core.plugins.browser.mcp_backend import PlaywrightMCPBackend

    llm = LLMClient(model=config.model, api_key=config.api_key, api_base=config.api_base)
    async with PlaywrightMCPBackend(headless=headless) as browser:
        agent = Agent(
            executor=Executor([browser]),
            context_builder=SimpleContextBuilder(
                system_prompt=f"{SYSTEM_PROMPT}\n{BROWSER_PROMPT}",
                user_context=f"Starting URL: {url}" if url else "",
            ),
            llm=llm,
            max_steps=max_steps,
            on_step=on_step,
        )
        yield agent, TraceSession(runs_dir)


async def _run_cli(args: argparse.Namespace) -> int:
    try:
        cfg = AgentConfig.from_env(model=args.model)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    print(f"Starting browser ({'headless' if args.headless else 'headed'})...", flush=True)
    try:
        async with create_browser_session(
            cfg, args.max_steps, url=args.url, headless=args.headless, on_step=print_step
        ) as (agent, session):
            result = await agent.run(args.task, session)
            summary = summarize(session.history, result.run_id)
    except ModuleNotFoundError as exc:
        if exc.name != "mcp":
            raise
        print("Browser tools require MCP. Run: uv sync --extra browser", file=sys.stderr)
        return 2
    return print_summary(summary, session.session_dir)


def main() -> None:
    parser = parser_for("browser-agent", "Browser Agent powered by Playwright MCP and LiteLLM.")
    parser.add_argument("--url", help="Ask the model to navigate to this URL first.")
    parser.add_argument("--headless", action="store_true", help="Run browser in headless mode.")
    run_cli(parser, _run_cli)


if __name__ == "__main__":
    main()
