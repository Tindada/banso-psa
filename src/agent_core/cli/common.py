import argparse
import asyncio
import sys
from pathlib import Path

from agent_core.agent import DEFAULT_MAX_STEPS
from agent_core.models import StepRecord
from agent_core.summary import RunSummary


def print_step(step: StepRecord) -> None:
    print(f"\n[Step {step.step}]")
    if step.tool_calls and step.assistant_content:
        print(f"  Thought: {step.assistant_content.strip()}")
    for tc, tr in zip(step.tool_calls, step.tool_results):
        status = "OK" if tr.ok else "ERR"
        print(f"  Tool: {tc.name}({tc.arguments}) -> [{status}] {tr.content[:140]}")
    u = step.usage
    print(
        f"  Usage: in={u.prompt_tokens} (cached={u.cached_tokens}), "
        f"out={u.completion_tokens}, cost=${u.cost_usd:.5f}, {step.latency_ms:.0f}ms"
    )


def print_summary(summary: RunSummary, session_dir: Path) -> int:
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
    print(f"Trace  : {session_dir}")
    print("=" * 60)
    return 0 if summary.status == "completed" else 1


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def parser_for(prog: str, description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument("task", help="Natural language task for the agent.")
    parser.add_argument("--model", help="LiteLLM model name (overrides LLM_MODEL in .env).")
    parser.add_argument(
        "--max-steps", type=_positive_int, default=DEFAULT_MAX_STEPS,
        help="Maximum steps >= 1 (default: %(default)s).",
    )
    return parser


def run_cli(parser: argparse.ArgumentParser, run) -> None:
    args = parser.parse_args()

    try:
        code = asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        code = 130
    raise SystemExit(code)
