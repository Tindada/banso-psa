import os
from unittest.mock import patch

import pytest

from banso_psa.app import env
from banso_psa.app.config import LLMConfig, SearchConfig


@patch.dict(os.environ, clear=True)
def test_env_precedence(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("LLM_MODEL=file\nLLM_API_KEY=file-key\nLLM_API_BASE=https://proxy.example/v1\n")
    load = env.load_dotenv
    monkeypatch.setattr(env, "load_dotenv", lambda: load(path))
    monkeypatch.setenv("LLM_MODEL", " environment ")
    monkeypatch.setenv("LLM_REASONING_EFFORT", " low ")
    monkeypatch.setenv("DEEPSEEK_API_KEY", " search-key ")
    assert env.load_search_config() == SearchConfig(
        LLMConfig("environment", "file-key", "https://proxy.example/v1", reasoning_effort="low"), "search-key"
    )


def test_missing_model_and_optional_provider_key(monkeypatch):
    monkeypatch.setattr(env, "load_dotenv", lambda: None)
    monkeypatch.setenv("LLM_MODEL", " ")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LLM_MODEL"):
        env.load_llm_config()
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4o")
    monkeypatch.setenv("LLM_REASONING_EFFORT", " ")
    config = env.load_llm_config()
    assert config.api_key is None and config.reasoning_effort is None


def test_direct_deepseek_key_fallback_and_redaction():
    llm = LLMConfig("deepseek/example", " model-key ", " ")
    assert SearchConfig(llm).deepseek_api_key == "model-key"
    config = SearchConfig(llm, "search-key")
    assert config.deepseek_api_key == "search-key"
    assert "model-key" not in repr(config)
    assert "search-key" not in repr(config)


@pytest.mark.parametrize("llm", [
    LLMConfig("deepseek/example", "model-key", "https://proxy.example"),
    LLMConfig("openai/example", "model-key"),
    LLMConfig("deepseek/example"),
])
def test_search_requires_independent_key(llm, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ignored")
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        SearchConfig(llm, " ")
