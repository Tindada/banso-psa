"""Load preset configuration from the environment and .env."""

import os

from dotenv import load_dotenv

from banso_psa.app.config import LLMConfig, SearchConfig, WebAPIConfig


def load_llm_config() -> LLMConfig:
    load_dotenv()
    return LLMConfig(
        model=os.getenv("LLM_MODEL", ""),
        api_key=os.getenv("LLM_API_KEY"),
        api_base=os.getenv("LLM_API_BASE"),
        reasoning_effort=os.getenv("LLM_REASONING_EFFORT"),
    )


def _web_api(prefix: str) -> WebAPIConfig:
    try:
        return WebAPIConfig(
            provider=os.getenv(f"{prefix}_PROVIDER", ""),
            api_key=os.getenv(f"{prefix}_API_KEY", ""),
            api_base=os.getenv(f"{prefix}_API_BASE"),
        )
    except ValueError as exc:
        raise ValueError(f"{prefix}: {exc} Check {prefix}_PROVIDER, {prefix}_API_KEY and {prefix}_API_BASE.") from None


def load_search_config() -> SearchConfig:
    llm = load_llm_config()
    return SearchConfig(llm=llm, search=_web_api("SEARCH"), fetch=_web_api("FETCH"))
