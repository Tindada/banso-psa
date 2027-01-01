import os
from unittest.mock import patch

import pytest

from banso_psa.app import env
from banso_psa.app.config import LLMConfig, SearchConfig, WebAPIConfig


@patch.dict(os.environ, clear=True)
def test_env_precedence(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("LLM_MODEL=file\nLLM_API_KEY=file-key\nLLM_API_BASE=https://proxy.example/v1\n")
    load = env.load_dotenv
    monkeypatch.setattr(env, "load_dotenv", lambda: load(path))
    monkeypatch.setenv("LLM_MODEL", " environment ")
    monkeypatch.setenv("LLM_REASONING_EFFORT", " low ")
    monkeypatch.setenv("SEARCH_PROVIDER", " DeepSeek ")
    monkeypatch.setenv("SEARCH_API_KEY", " search-key ")
    monkeypatch.setenv("FETCH_PROVIDER", "deepseek")
    monkeypatch.setenv("FETCH_API_KEY", "fetch-key")
    monkeypatch.setenv("FETCH_API_BASE", "https://fetch.example/tools/")
    assert env.load_search_config() == SearchConfig(
        LLMConfig("environment", "file-key", "https://proxy.example/v1", reasoning_effort="low"),
        WebAPIConfig("deepseek", "search-key"),
        WebAPIConfig("deepseek", "fetch-key", "https://fetch.example/tools"),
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


@patch.dict(os.environ, clear=True)
def test_independent_keys_and_redaction(monkeypatch):
    monkeypatch.setattr(env, "load_dotenv", lambda: None)
    monkeypatch.setenv("LLM_MODEL", "deepseek/test")
    monkeypatch.setenv("LLM_API_KEY", "model-key")
    for tool in ("SEARCH", "FETCH"):
        monkeypatch.setenv(f"{tool}_PROVIDER", "deepseek")
        with pytest.raises(ValueError, match=f"{tool}_API_KEY"):
            env.load_search_config()
        monkeypatch.setenv(f"{tool}_API_KEY", f"{tool.lower()}-key")
    assert "-key" not in repr(env.load_search_config())


@pytest.mark.parametrize("base", ["file:///tmp", "https://user:pwd@example.org", "https://x/?key=secret"])
def test_invalid_base(base):
    with pytest.raises(ValueError, match="base"):
        WebAPIConfig("deepseek", "key", base)


def test_unknown_provider():
    valid = WebAPIConfig("deepseek", "key")
    unknown = WebAPIConfig("unknown", "key")
    with pytest.raises(ValueError, match="search provider"):
        SearchConfig(LLMConfig("fake"), unknown, valid)
    with pytest.raises(ValueError, match="fetch provider"):
        SearchConfig(LLMConfig("fake"), valid, unknown)
