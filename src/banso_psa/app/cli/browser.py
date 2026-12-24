import argparse
import sys

from banso_psa.app.presets import open_browser_agent
from banso_psa.core.config import AgentConfig
from banso_psa.core.trace import TraceSession

from .common import CLI_RUNS_DIR, parser_for, print_result, print_step, run_cli, with_starting_url


async def _run_cli(args: argparse.Namespace) -> int:
    try:
        cfg = AgentConfig.from_env(model=args.model)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    print(f"Starting browser ({'headless' if args.headless else 'headed'})...", flush=True)
    try:
        async with open_browser_agent(
            cfg, args.max_steps, headless=args.headless, on_step=print_step,
        ) as agent:
            session = TraceSession.create(CLI_RUNS_DIR)
            result = await agent.run(with_starting_url(args.task, args.url), session)
    except ModuleNotFoundError as exc:
        if exc.name != "mcp":
            raise
        print("Browser tools require MCP. Run: uv sync --extra browser", file=sys.stderr)
        return 2
    return print_result(result, session)


def main() -> None:
    parser = parser_for("browser-agent", "Browser Agent powered by Playwright MCP and LiteLLM.")
    parser.add_argument("--url", help="Ask the model to navigate to this URL first.")
    parser.add_argument("--headless", action="store_true", help="Run browser in headless mode.")
    run_cli(parser, _run_cli)


if __name__ == "__main__":
    main()
