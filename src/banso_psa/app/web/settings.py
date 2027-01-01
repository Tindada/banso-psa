"""Local Web settings. Only the server chooses the user and reads stored keys."""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from banso_psa.app.config import LLMConfig, SearchConfig, WebAPIConfig
from banso_psa.app.web.config_store import ConfigStore

router = APIRouter()
LOCAL_USER = "local"


class SettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    model: str = Field(min_length=1)
    api_base: str | None
    reasoning_effort: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    deepseek_api_key: str | None = Field(default=None, repr=False)

    def merge(self, current: SearchConfig | None) -> SearchConfig:
        effort = self.reasoning_effort
        key = self.api_key
        search_key = self.deepseek_api_key
        if current:
            old = current.llm
            same_endpoint = old.api_base == (self.api_base or None)
            if "reasoning_effort" not in self.model_fields_set and same_endpoint and old.model == self.model:
                effort = old.reasoning_effort
            if "api_key" not in self.model_fields_set:
                # An unqualified model name does not identify its provider.
                provider, separator, _ = self.model.partition("/")
                same_provider = provider and separator and old.model.startswith(f"{provider}/")
                if not same_endpoint or (old.model != self.model and not same_provider):
                    raise HTTPException(422, "Provide a model key when changing provider or endpoint.")
                key = old.api_key
            if "deepseek_api_key" not in self.model_fields_set:
                search_key = current.search.api_key
        if not key:
            raise HTTPException(422, "A model API key is required.")
        try:
            llm = LLMConfig(self.model, key, self.api_base, reasoning_effort=effort)
            if not search_key and llm.model.startswith("deepseek/") and not llm.api_base:
                search_key = llm.api_key
            if not search_key:
                raise ValueError("A DeepSeek search key is required for this model or endpoint.")
            tools = WebAPIConfig(provider="deepseek", api_key=search_key)
            return SearchConfig(llm=llm, search=tools, fetch=tools)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None


def public_settings(config: SearchConfig | None) -> dict:
    return {
        "configured": config is not None,
        "model": config.llm.model if config else None,
        "api_base": config.llm.api_base if config else None,
        "reasoning_effort": config.llm.reasoning_effort if config else None,
        "has_api_key": bool(config and config.llm.api_key),
        "has_deepseek_api_key": bool(config and config.search.api_key),
    }


@router.get("/settings")
async def get_settings(request: Request):
    store: ConfigStore = request.app.state.config_store
    return public_settings(await store.load(LOCAL_USER))


@router.put("/settings")
async def put_settings(update: SettingsUpdate, request: Request):
    store: ConfigStore = request.app.state.config_store
    async with request.app.state.settings_lock:
        config = update.merge(await store.load(LOCAL_USER))
        await store.save(LOCAL_USER, config)
    return public_settings(config)
