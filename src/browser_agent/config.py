from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass
class AgentConfig:
    model: str = "deepseek/deepseek-flash"
    max_steps: int = 20
    headless: bool = False
    api_key: str | None = None

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        max_steps: int | None = None,
        headless: bool = False,
    ) -> AgentConfig:
        load_dotenv()
        resolved_model = model or os.getenv("BROWSER_AGENT_MODEL", "deepseek/deepseek-flash")
        api_key = os.getenv("DEEPSEEK_API_KEY") if resolved_model.startswith("deepseek/") else None
        return cls(
            model=resolved_model,
            max_steps=max_steps if max_steps is not None else 20,
            headless=headless,
            api_key=api_key,
        )
