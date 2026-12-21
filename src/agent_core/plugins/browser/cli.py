from __future__ import annotations

import argparse
import asyncio
import sys

from agent_core.agent import DEFAULT_MAX_STEPS, Agent
from agent_core.config import AgentConfig
from agent_core.context.builder import SYSTEM_PROMPT, SimpleContextBuilder
from agent_core.executor import Executor
from agent_core.llm.client import LLMClient
from agent_core.models import StepRecord

BROWSER_PROMPT = """If a starting URL is provided, navigate to it first.
Use observe() to inspect the page.
Only use element refs from the latest snapshot."""


def _print_step(step: StepRecord) -> None:
    print(f"\n[Step {step.step}]")
    if step.assistant_content:
        print(f"  Thought: {step.assistant_content.strip()}")
    for tc, tr in zip(step.tool_calls, step.tool_results):
        status = "SKIP" if tr.skipped else ("OK" if tr.ok else "ERR")
        print(f"  Tool: {tc.name}({tc.arguments}) -> [{status}] {tr.content[:140]}")
    u = step.usage
    print(
        f"  Usage: in={u.prompt_tokens} (cached={u.cached_tokens}), "
        f"out={u.completion_tokens}, cost=${u.cost_usd:.5f}, {step.latency_ms:.0f}ms"
    )


async def _run_cli(args: argparse.Namespace) -> int:
    try:
        from .mcp_backend import PlaywrightMCPBackend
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
            on_step=_print_step,
        )
        summary = await agent.run(task=args.task)

    print("\n" + "=" * 60)
    print(f"Status : {summary.status}")
    if summary.final_answer:
        print(f"Answer : {summary.final_answer}")
    if summary.error:
        print(f"Error  : {summary.error}")
    print(
        f"Stats  : steps={summary.steps}, tokens={summary.total_prompt_tokens + summary.total_completion_tokens} "
        f"(cached={summary.total_cached_tokens}), cost=${summary.total_cost_usd:.5f}, time={summary.duration_s:.1f}s"
    )
    print(f"Trace  : {summary.run_dir}")
    print("=" * 60)
    if summary.status == "interrupted":
        return 130
    return 0 if summary.status == "completed" else 1


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="browser-agent",
        description="Minimal pure-text Browser Agent powered by @playwright/mcp and LiteLLM.",
    )
    parser.add_argument("task", help="Natural language task for the browser agent.")
    parser.add_argument("--url", help="Ask the model to navigate to this URL first.")
    parser.add_argument("--model", help="LiteLLM model name (overrides LLM_MODEL in .env).")
    parser.add_argument(
        "--max-steps", type=_positive_int, default=DEFAULT_MAX_STEPS,
        help="Maximum steps >= 1 (default: %(default)s).",
    )
    parser.add_argument("--headless", action="store_true", help="Run browser in headless mode.")
    args = parser.parse_args()

    try:
        code = asyncio.run(_run_cli(args))
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        code = 130
    raise SystemExit(code)


if __name__ == "__main__":
    main()
