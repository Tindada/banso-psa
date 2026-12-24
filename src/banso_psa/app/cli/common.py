import argparse
import asyncio
import sys

from banso_psa.app.stats import run_stats
from banso_psa.core.agent import DEFAULT_MAX_STEPS
from banso_psa.core.models import RunFinished, StepRecord
from banso_psa.core.trace import TraceSession

CLI_RUNS_DIR = "runs/cli"


def with_starting_url(task: str, url: str | None) -> str:
    return f"{task}\n\nStarting URL: {url}" if url else task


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


def print_result(result: RunFinished, session: TraceSession) -> int:
    stats = run_stats(session.history, result)
    tokens = stats["prompt_tokens"] + stats["completion_tokens"]

    print("\n" + "=" * 60)
    print(f"Status : {result.status}")
    if result.final_answer:
        print(f"Answer : {result.final_answer}")
    if result.error:
        print(f"Error  : {result.error}")
    print(
        f"Stats  : steps={stats['steps']}, tokens={tokens} "
        f"(cached={stats['cached_tokens']}), cost=${stats['cost_usd']:.5f}, "
        f"time={stats['duration_s']:.1f}s"
    )
    print(f"Trace  : {session.session_dir}")
    print("=" * 60)
    return 0 if result.status == "completed" else 1


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def parser_for(prog: str, description: str, *, interactive: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description=description)
    if not interactive:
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
