from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from browser_agent.models import Observation, ToolCall, ToolResult


class BrowserBackend(ABC):
    """Abstract browser backend interface for pluggable observation and execution."""

    @abstractmethod
    async def __aenter__(self) -> BrowserBackend:
        ...

    @abstractmethod
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        ...

    @abstractmethod
    def tools(self) -> list[dict[str, Any]]:
        """Return the browser's model-facing tool schemas."""
        ...

    @abstractmethod
    async def observe(self) -> Observation:
        """Capture the current page state (URL, title, accessibility snapshot)."""
        ...

    @abstractmethod
    async def execute(self, call: ToolCall) -> ToolResult:
        """Validate and execute one call. Raise only for fatal errors."""
        ...
