from contextlib import asynccontextmanager

import pytest

from banso_psa.app.config import LLMConfig, SearchConfig, WebAPIConfig

TOOLS = WebAPIConfig("deepseek", "search-key")
FAKE_CONFIG = SearchConfig(LLMConfig("fake", "model-key"), TOOLS, TOOLS)


@asynccontextmanager
async def web_client(config=FAKE_CONFIG):
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from banso_psa.app.web.app import app
    from banso_psa.app.web.settings import LOCAL_USER

    async with app.router.lifespan_context(app):
        store = app.state.config_store
        if config is not None:
            await store.save(LOCAL_USER, config)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client, app.state.manager, store
