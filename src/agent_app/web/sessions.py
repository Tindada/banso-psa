"""Manage active Search conversations independently of FastAPI."""

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass

from agent_app.presets import open_search_session
from agent_core.agent import Agent
from agent_core.config import AgentConfig
from agent_core.models import RunFinished
from agent_core.trace import TraceSession


class SessionBusyError(RuntimeError):
    pass


@dataclass
class WebSession:
    agent: Agent
    trace: TraceSession
    resources: AsyncExitStack
    closing: bool = False

    async def run(self, message: str) -> RunFinished:
        if self.closing or self.trace.run_lock.locked():
            raise SessionBusyError("Session is closing or busy")
        return await self.agent.run(message, self.trace)


class SessionManager:
    def __init__(self):
        self._sessions: dict[str, WebSession] = {}

    async def create(self) -> str:
        config = AgentConfig.from_env()
        async with AsyncExitStack() as stack:
            agent, trace = await stack.enter_async_context(
                open_search_session(config, runs_dir="runs/web")
            )
            # Keep the sandbox open after create() returns, until close() is called.
            self._sessions[trace.session_id] = WebSession(agent, trace, stack.pop_all())
            return trace.session_id

    def get(self, session_id: str) -> WebSession:
        return self._sessions[session_id]

    def list_sessions(self) -> list[str]:
        return list(self._sessions)

    async def close(self, session_id: str) -> None:
        session = self._sessions.pop(session_id)
        session.closing = True
        # Agent.run holds this lock while using the sandbox.
        async with session.trace.run_lock:
            await session.resources.aclose()

    async def close_all(self) -> None:
        async with asyncio.TaskGroup() as group:
            for session_id in self.list_sessions():
                group.create_task(self.close(session_id))
