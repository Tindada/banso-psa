from __future__ import annotations

import argparse
import asyncio
import sys

from browser_agent.browser.mcp_backend import PlaywrightMCPBackend
from browser_agent.config import AgentConfig
from browser_agent.core.agent import BrowserAgent
from browser_agent.llm.client import LLMClient
from browser_agent.models import StepRecord


def _print_step(step: StepRecord) -> None:
    url = step.observation.url if step.observation else ""
    print(f"\n[Step {step.step}] {url or '(blank)'}")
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
        cfg = AgentConfig.from_env(
            model=args.model,
            max_steps=args.max_steps,
            headless=args.headless,
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    llm = LLMClient(model=cfg.model, api_key=cfg.api_key, api_base=cfg.api_base)

    print(f"Starting browser ({'headless' if cfg.headless else 'headed'})...", flush=True)
    async with PlaywrightMCPBackend(headless=cfg.headless) as browser:
        agent = BrowserAgent(
            browser=browser,
            llm=llm,
            max_steps=cfg.max_steps,
            on_step=_print_step,
        )
        summary = await agent.run(task=args.task, start_url=args.url)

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
    parser.add_argument("--url", default=None, help="Optional starting URL.")
    parser.add_argument("--model", default=None, help="LiteLLM model name (overrides LLM_MODEL in .env).")
    parser.add_argument("--max-steps", type=_positive_int, default=20, help="Maximum steps >= 1 (default: 20).")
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
