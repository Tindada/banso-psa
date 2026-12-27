"""Load preset configuration from the environment and .env."""

import os

from dotenv import load_dotenv

from banso_psa.app.config import LLMConfig, SearchConfig


def load_llm_config() -> LLMConfig:
    load_dotenv()
    return LLMConfig(
        model=os.getenv("LLM_MODEL", ""),
        api_key=os.getenv("LLM_API_KEY"),
        api_base=os.getenv("LLM_API_BASE"),
    )


def load_search_config() -> SearchConfig:
    llm = load_llm_config()
    return SearchConfig(llm=llm, deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", ""))
