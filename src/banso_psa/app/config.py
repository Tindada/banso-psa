"""Validated preset inputs, independent of the configuration source."""

from dataclasses import dataclass, field

from pydantic import HttpUrl


@dataclass(frozen=True)
class LLMConfig:
    model: str
    api_key: str | None = field(default=None, repr=False)
    api_base: str | None = None
    reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        model = self.model.strip()
        if not model:
            raise ValueError("No model configured. Set LLM_MODEL.")
        effort = (self.reasoning_effort or "").strip() or None
        if effort not in (None, "none", "low", "high", "max"):
            raise ValueError("Reasoning effort must be none, low, high, max or blank.")
        object.__setattr__(self, "reasoning_effort", effort)
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "api_key", (self.api_key or "").strip() or None)
        object.__setattr__(self, "api_base", (self.api_base or "").strip() or None)


@dataclass(frozen=True)
class WebAPIConfig:
    provider: str
    api_key: str = field(repr=False)
    api_base: str | None = None

    def __post_init__(self) -> None:
        provider = self.provider.strip().lower()
        key = self.api_key.strip()
        base = (self.api_base or "").strip() or None
        if not provider or not key:
            raise ValueError("Provider and API key are required.")
        if base:
            try:
                url = HttpUrl(base)
            except ValueError:
                raise ValueError("Invalid web API base URL.") from None
            if url.username or url.password or url.query is not None or url.fragment is not None:
                raise ValueError("Web API base must omit credentials, query and fragment.")
            base = str(url).rstrip("/")
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "api_key", key)
        object.__setattr__(self, "api_base", base)


@dataclass(frozen=True)
class SearchConfig:
    llm: LLMConfig
    search: WebAPIConfig
    fetch: WebAPIConfig

    def __post_init__(self) -> None:
        from banso_psa.core.plugins.code.sdk.adapters import FETCH_ADAPTERS, SEARCH_ADAPTERS

        if self.search.provider not in SEARCH_ADAPTERS:
            raise ValueError("Unsupported search provider.")
        if self.fetch.provider not in FETCH_ADAPTERS:
            raise ValueError("Unsupported fetch provider.")
