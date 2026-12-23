"""Build agents and manage their session-scoped tools."""

import os
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from agent_core.agent import DEFAULT_MAX_STEPS, Agent
from agent_core.config import AgentConfig
from agent_core.context.builder import SYSTEM_PROMPT, SimpleContextBuilder
from agent_core.executor import Executor
from agent_core.llm.client import LLMClient
from agent_core.models import StepRecord
from agent_core.plugins.code.prompts import SEARCH_PROMPT
from agent_core.trace import TraceSession

BROWSER_PROMPT = """Navigate to the starting URL only on the first turn, if provided.
On follow-up requests, observe the current page before interacting.
Use observe() to inspect the page.
Only use element refs from the latest snapshot."""


@asynccontextmanager
async def open_search_session(
    config: AgentConfig,
    max_steps: int = DEFAULT_MAX_STEPS,
    *,
    runs_dir: str | Path = "runs",
    on_step: Callable[[StepRecord], None] | None = None,
) -> AsyncGenerator[tuple[Agent, TraceSession], None]:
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
                on_step=on_step,
            )
            yield agent, TraceSession(runs_dir)


@asynccontextmanager
async def open_browser_session(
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
