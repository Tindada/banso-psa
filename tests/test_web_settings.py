import os

import pytest

from banso_psa.app.config import LLMConfig, SearchConfig, WebAPIConfig
from banso_psa.app.web.config_store import ConfigStoreError, JsonConfigStore
from tests.web_client import FAKE_CONFIG, web_client


async def test_user_settings_persist_separately(tmp_path):
    store = JsonConfigStore(tmp_path)
    first = FAKE_CONFIG
    second = SearchConfig(LLMConfig("openai/test", "second"), first.search, WebAPIConfig("deepseek", "fetch"))
    await store.save("alice", first)
    await store.save("bob", second)
    reopened = JsonConfigStore(tmp_path)
    assert await reopened.load("alice") == first
    assert await reopened.load("bob") == second
    assert await reopened.load("unknown") is None
    if os.name == "posix":
        assert (tmp_path / "alice.json").stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError):
        await store.save("../outside", first)
    for invalid in ("{", "{}"):
        (tmp_path / "alice.json").write_text(invalid)
        with pytest.raises(ConfigStoreError):
            await store.load("alice")


async def test_settings_round_trip_and_search_key_fallback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fields = {"model": "deepseek/test", "api_base": None}
    async with web_client(config=None) as (client, _, store):
        assert (await client.get("/settings")).json()["configured"] is False
        response = await client.put("/settings", json={**fields, "api_key": "first-key"})
        assert response.json() == dict(fields, reasoning_effort=None, configured=True, has_api_key=True, has_deepseek_api_key=True)
        assert (await client.get("/settings")).json() == response.json()
        await client.put("/settings", json={**fields, "api_key": "next-key"})
        config = await store.load("local")
        assert config.llm.api_key == "next-key" and config.search.api_key == "first-key"
        await client.put("/settings", json={**fields, "deepseek_api_key": None})
        config = await store.load("local")
        assert config.search == config.fetch == WebAPIConfig("deepseek", "next-key")


async def test_settings_reject_unsafe_updates_without_leaking_keys(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tools = WebAPIConfig("deepseek", "search-secret")
    initial = SearchConfig(LLMConfig("openai/test", "old-secret"), tools, tools)
    fields = {"model": "openai/another", "api_base": None}
    async with web_client(initial) as (client, _, store):
        for update in (
            {"api_base": "https://other.example"},
            {"model": "another/test"},
            {"reasoning_effort": "invalid-secret"},
            {"api_key": ""},
            {"deepseek_api_key": None},
            {"search": {"api_base": "https://other.example"}},
            {"fetch": {"provider": "other"}},
            {"user_id": "bob", "api_key": "new-secret"},
            {"api_key": ["new-secret"]},
        ):
            response = await client.put("/settings", json={**fields, **update})
            assert response.status_code == 422
            assert "secret" not in response.text
        assert await store.load("local") == initial
        response = await client.put("/settings", json={**fields, "api_base": "https://other.example",
                                                       "api_key": "new-secret"})
        assert response.status_code == 200 and "secret" not in response.text
        assert (await store.load("local")).llm.api_key == "new-secret"


async def test_reasoning_effort_updates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fields = {"model": "openai/test", "api_base": None}
    async with web_client() as (client, _, _):
        async def update(**changes):
            response = await client.put("/settings", json={**fields, **changes})
            assert response.status_code == 200
            return response.json()["reasoning_effort"]

        assert await update(api_key="key", reasoning_effort="none") == "none"
        assert (await client.get("/settings")).json()["reasoning_effort"] == "none"
        assert await update() == "none"
        assert await update(reasoning_effort=None) is None
        assert await update(reasoning_effort="high") == "high"
        assert await update(model="openai/other") is None
        assert await update(reasoning_effort="max") == "max"
        assert await update(api_base="https://example.org", api_key="new") is None
