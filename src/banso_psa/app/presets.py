"""Build agents and manage their session-scoped tools."""

from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager

from banso_psa.app.config import LLMConfig, SearchConfig
from banso_psa.core.agent import DEFAULT_MAX_STEPS, Agent
from banso_psa.core.context.builder import SYSTEM_PROMPT, SimpleContextBuilder
from banso_psa.core.executor import Executor
from banso_psa.core.llm.client import LLMClient
from banso_psa.core.models import StepRecord

SANDBOX_RESET = "The Python sandbox was reset before this turn. Earlier variables and files are unavailable."

BROWSER_PROMPT = """Navigate to the starting URL only on the first turn, if provided.
On follow-up requests, observe the current page before interacting.
Use observe() to inspect the page.
Only use element refs from the latest snapshot."""


def _build_llm(config: LLMConfig) -> LLMClient:
    return LLMClient(
        model=config.model,
        api_key=config.api_key,
        api_base=config.api_base,
        reasoning_effort=config.reasoning_effort,
    )


@asynccontextmanager
async def open_search_agent(
    config: SearchConfig,
    max_steps: int = DEFAULT_MAX_STEPS,
    *,
    on_step: Callable[[StepRecord], None] | None = None,
) -> AsyncGenerator[Agent, None]:
    from banso_psa.core.plugins.code.prompts import SEARCH_PROMPT
    from banso_psa.core.plugins.code.provider import CodeToolProvider
    from banso_psa.core.plugins.code.runtime import MontyRuntime
    from banso_psa.core.plugins.code.sdk.adapters import FETCH_ADAPTERS, SEARCH_ADAPTERS
    from banso_psa.core.plugins.code.sdk.excel import ExcelSDK
    from banso_psa.core.plugins.code.sdk.http import HttpSDK
    from banso_psa.core.plugins.code.sdk.pdf import PDFSDK
    from banso_psa.core.plugins.code.sdk.web import WebSDK

    llm = _build_llm(config.llm)
    search = SEARCH_ADAPTERS[config.search.provider](api_key=config.search.api_key, api_base=config.search.api_base)
    fetch = FETCH_ADAPTERS[config.fetch.provider](api_key=config.fetch.api_key, api_base=config.fetch.api_base)
    async with WebSDK(search, fetch) as web, HttpSDK() as http:
        functions = {
            "search": web.search,
            "fetch": web.fetch,
            "get": http.get,
            "read_excel": ExcelSDK().read_excel,
            "read_pdf": PDFSDK().read_pdf,
        }
        async with MontyRuntime.open(functions) as runtime:
            yield Agent(
                executor=Executor([CodeToolProvider(runtime)]),
                context_builder=SimpleContextBuilder(system_prompt=f"{SYSTEM_PROMPT}\n{SEARCH_PROMPT}"),
                llm=llm,
                max_steps=max_steps,
                on_step=on_step,
                resume_notice=SANDBOX_RESET,
            )


@asynccontextmanager
async def open_browser_agent(
    config: LLMConfig,
    max_steps: int = DEFAULT_MAX_STEPS,
    *,
    headless: bool = False,
    on_step: Callable[[StepRecord], None] | None = None,
) -> AsyncGenerator[Agent, None]:
    from banso_psa.core.plugins.browser.mcp_backend import PlaywrightMCPBackend

    llm = _build_llm(config)
    async with PlaywrightMCPBackend(headless=headless) as browser:
        yield Agent(
            executor=Executor([browser]),
            context_builder=SimpleContextBuilder(system_prompt=f"{SYSTEM_PROMPT}\n{BROWSER_PROMPT}"),
            llm=llm,
            max_steps=max_steps,
            on_step=on_step,
        )
