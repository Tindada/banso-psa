import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path

from agent_core.agent import Agent
from agent_core.config import AgentConfig
from agent_core.context.builder import SYSTEM_PROMPT, SimpleContextBuilder
from agent_core.executor import Executor
from agent_core.llm.client import LLMClient
from agent_core.models import RunSummary, StepRecord
from agent_core.plugins.code.prompts import SEARCH_PROMPT

from .common import parser_for, print_step, print_summary, run_cli


async def run_search(
    task: str,
    config: AgentConfig,
    max_steps: int,
    *,
    runs_dir: str | Path = "runs",
    on_step: Callable[[StepRecord], None] | None = None,
) -> RunSummary:
    from agent_core.plugins.code.provider import CodeToolProvider
    from agent_core.plugins.code.runtime import MontyRuntime
    from agent_core.plugins.code.sdk.deepseek import DeepSeekSDK
    from agent_core.plugins.code.sdk.excel import ExcelSDK
    from agent_core.plugins.code.sdk.http import HttpSDK
    from agent_core.plugins.code.sdk.pdf import PDFSDK

    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key and config.model.startswith("deepseek/") and not config.api_base:
        key = config.api_key
    if not key:
        raise ValueError("Set DEEPSEEK_API_KEY for web search.")

    llm = LLMClient(model=config.model, api_key=config.api_key, api_base=config.api_base)
    async with DeepSeekSDK(key) as deepseek, HttpSDK() as http:
        functions = {
            "search": deepseek.search,
            "fetch": deepseek.fetch,
            "get": http.get,
            "read_excel": ExcelSDK().read_excel,
            "read_pdf": PDFSDK().read_pdf,
        }
        async with MontyRuntime.open(functions) as runtime:
            agent = Agent(
                executor=Executor([CodeToolProvider(runtime)]),
                context_builder=SimpleContextBuilder(system_prompt=f"{SYSTEM_PROMPT}\n{SEARCH_PROMPT}"),
                llm=llm,
                max_steps=max_steps,
                runs_dir=runs_dir,
                on_step=on_step,
            )
            return await agent.run(task=task)


async def _run_cli(args: argparse.Namespace) -> int:
    try:
        cfg = AgentConfig.from_env(model=args.model)
        summary = await run_search(args.task, cfg, args.max_steps, on_step=print_step)
    except ModuleNotFoundError as exc:
        if exc.name not in {"pydantic_monty", "httpx", "aiohttp", "openpyxl", "defusedxml", "pypdf"}:
            raise
        print("Search tools require: uv sync --extra search", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    return print_summary(summary)


def main() -> None:
    run_cli(parser_for("search-agent", "Search the web with Python in Monty."), _run_cli)


if __name__ == "__main__":
    main()
