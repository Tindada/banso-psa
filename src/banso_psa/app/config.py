"""Validated preset inputs, independent of the configuration source."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LLMConfig:
    model: str
    api_key: str | None = field(default=None, repr=False)
    api_base: str | None = None

    def __post_init__(self) -> None:
        model = self.model.strip()
        if not model:
            raise ValueError("No model configured. Set LLM_MODEL.")
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "api_key", (self.api_key or "").strip() or None)
        object.__setattr__(self, "api_base", (self.api_base or "").strip() or None)


@dataclass(frozen=True)
class SearchConfig:
    llm: LLMConfig
    deepseek_api_key: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        key = self.deepseek_api_key.strip()
        if not key and self.llm.model.startswith("deepseek/") and not self.llm.api_base:
            key = self.llm.api_key or ""
        if not key:
            raise ValueError("Set DEEPSEEK_API_KEY for web search.")
        object.__setattr__(self, "deepseek_api_key", key)
