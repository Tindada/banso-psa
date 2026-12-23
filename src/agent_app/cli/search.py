import argparse
import sys

from agent_core.config import AgentConfig
from agent_app.presets import open_search_session

from .common import CLI_RUNS_DIR, parser_for, print_result, print_step, run_cli


async def _run_cli(args: argparse.Namespace) -> int:
    try:
        cfg = AgentConfig.from_env(model=args.model)
        async with open_search_session(cfg, args.max_steps, runs_dir=CLI_RUNS_DIR, on_step=print_step) as (agent, session):
            result = await agent.run(args.task, session)
    except ModuleNotFoundError as exc:
        if exc.name not in {"pydantic_monty", "httpx", "aiohttp", "openpyxl", "defusedxml", "pypdf"}:
            raise
        print("Search tools require: uv sync --extra search", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    return print_result(result, session)


def main() -> None:
    run_cli(parser_for("search-agent", "Search the web with Python in Monty."), _run_cli)


if __name__ == "__main__":
    main()
