from __future__ import annotations

from abc import ABC, abstractmethod

from browser_agent.trace.models import Observation, ToolCall, ToolResult


class BrowserBackend(ABC):
    """Abstract browser backend interface for pluggable observation and execution."""

    @abstractmethod
    async def __aenter__(self) -> BrowserBackend:
        ...

    @abstractmethod
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        ...

    @abstractmethod
    async def observe(self) -> Observation:
        """Capture the current page state (URL, title, accessibility snapshot)."""
        ...

    @abstractmethod
    async def execute(self, call: ToolCall) -> ToolResult:
        """Execute a single validated tool call and return a recoverable ToolResult."""
        ...
