import argparse
import asyncio
import sys

from banso_psa.app.presets import open_browser_agent, open_search_agent
from banso_psa.core.config import AgentConfig
from banso_psa.core.trace import TraceSession

from .common import CLI_RUNS_DIR, parser_for, run_cli, with_starting_url


async def _read_turn() -> str:
    if sys.platform == "win32":
        return input("> " if sys.stdin.isatty() else "").strip()
    if not sys.stdin.isatty():
        return input().strip()

    # Keep the browser transport responsive while waiting for terminal input.
    print("> ", end="", flush=True)
    loop = asyncio.get_running_loop()
    ready = asyncio.Event()
    loop.add_reader(sys.stdin, ready.set)
    try:
        await ready.wait()
        line = sys.stdin.readline()
        if not line:
            raise EOFError
        return line.strip()
    finally:
        loop.remove_reader(sys.stdin)


async def _run_cli(args: argparse.Namespace) -> int:
    if args.mode == "search" and (args.url or args.headless):
        print("--url and --headless require browser mode.", file=sys.stderr)
        return 2
    try:
        config = AgentConfig.from_env(model=args.model)
        if args.mode == "browser":
            context = open_browser_agent(config, args.max_steps, headless=args.headless)
        else:
            context = open_search_agent(config, args.max_steps)

        async with context as agent:
            session = TraceSession.create(CLI_RUNS_DIR)
            starting_url = args.url
            print(f"Trace: {session.session_dir}  ·  /exit to quit", file=sys.stderr)
            while True:
                try:
                    task = await _read_turn()
                except EOFError:
                    break
                if task == "/exit":
                    break
                if not task:
                    continue

                if starting_url:
                    task = with_starting_url(task, starting_url)
                    starting_url = None
                result = await agent.run(task, session)
                if result.error:
                    print(result.error.splitlines()[0], file=sys.stderr)
                else:
                    print(result.final_answer or "(empty reply)", flush=True)
    except ModuleNotFoundError as exc:
        if exc.name not in {"mcp", "pydantic_monty", "httpx", "aiohttp", "openpyxl", "defusedxml", "pypdf"}:
            raise
        print(f"Missing {exc.name}. Run: uv sync --extra {args.mode}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    return 0


def main() -> None:
    parser = parser_for("agent-chat", "Chat with a search or browser agent.", interactive=True)
    parser.add_argument("mode", choices=["search", "browser"], nargs="?", default="search")
    parser.add_argument("--url", help="Starting URL for browser mode.")
    parser.add_argument("--headless", action="store_true", help="Hide the browser window.")
    run_cli(parser, _run_cli)


if __name__ == "__main__":
    main()
