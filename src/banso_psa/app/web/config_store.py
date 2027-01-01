"""Per-user persistence for Web search settings."""

import asyncio
import json
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol

from banso_psa.app.config import LLMConfig, SearchConfig, WebAPIConfig


class ConfigStore(Protocol):
    async def load(self, user_id: str) -> SearchConfig | None: ...

    async def save(self, user_id: str, config: SearchConfig) -> None: ...


class ConfigStoreError(Exception):
    """Settings could not be read or written."""


class JsonConfigStore:
    def __init__(self, root: Path):
        self.root = root

    def _path(self, user_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", user_id):
            raise ValueError("Invalid user ID.")
        return self.root / f"{user_id}.json"

    async def load(self, user_id: str) -> SearchConfig | None:
        path = self._path(user_id)
        try:
            data = json.loads(await asyncio.to_thread(path.read_text, encoding="utf-8"))
            llm = LLMConfig(**data["llm"])
            if not llm.api_key:
                raise ValueError("Missing model key.")
            return SearchConfig(llm, WebAPIConfig(**data["search"]), WebAPIConfig(**data["fetch"]))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ConfigStoreError("Could not read Web settings.") from exc

    async def save(self, user_id: str, config: SearchConfig) -> None:
        if not config.llm.api_key:
            raise ValueError("Missing model key.")
        await asyncio.to_thread(self._write, self._path(user_id), config)

    @staticmethod
    def _write(path: Path, config: SearchConfig) -> None:
        try:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete_on_close=False) as tmp:
                json.dump(asdict(config), tmp, indent=2)
                tmp.close()
                Path(tmp.name).replace(path)
        except OSError as exc:
            raise ConfigStoreError("Could not save Web settings.") from exc
