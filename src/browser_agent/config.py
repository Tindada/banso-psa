from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass
class AgentConfig:
    model: str
    max_steps: int = 20
    headless: bool = False
    api_key: str | None = None
    api_base: str | None = None

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        max_steps: int | None = None,
        headless: bool = False,
    ) -> AgentConfig:
        load_dotenv()
        resolved_model = (model or os.getenv("LLM_MODEL") or "").strip()
        if not resolved_model:
            raise ValueError(
                "No model configured. Set LLM_MODEL in .env (e.g. deepseek/deepseek-flash) "
                "or pass --model."
            )

        api_key = (os.getenv("LLM_API_KEY") or "").strip() or None
        api_base = (os.getenv("LLM_API_BASE") or "").strip() or None
        return cls(
            model=resolved_model,
            max_steps=max_steps if max_steps is not None else 20,
            headless=headless,
            api_key=api_key,
            api_base=api_base,
        )
