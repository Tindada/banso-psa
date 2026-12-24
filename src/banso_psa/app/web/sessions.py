"""Manage active Search conversations independently of FastAPI."""

import asyncio
import logging
import os
import re
import shutil
import stat
import time
from contextlib import AsyncExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from banso_psa.app.presets import open_search_agent
from banso_psa.core.agent import Agent
from banso_psa.core.config import AgentConfig
from banso_psa.core.models import Event, RunFinished, UserMessage
from banso_psa.core.trace import TraceSession

logger = logging.getLogger(__name__)
TITLE_LENGTH = 32


class SessionBusyError(RuntimeError):
    pass


class SessionHistoryError(RuntimeError):
    pass


@dataclass
class WebSession:
    agent: Agent
    trace: TraceSession
    resources: AsyncExitStack
    closing: bool = False
    idle_since: float = field(default_factory=time.monotonic)
    current_task: asyncio.Task | None = None

    async def run(self, message: str) -> RunFinished:
        if self.closing or self.trace.run_lock.locked():
            raise SessionBusyError("Session is closing or busy")
        task = asyncio.current_task()
        self.current_task = task
        try:
            return await self.agent.run(message, self.trace)
        except asyncio.CancelledError:
            # Only an explicit interrupt clears the reference before the task exits.
            if self.current_task is not None:
                raise
            result = self.trace.history[-1]
            if not isinstance(result, RunFinished) or result.status != "interrupted":
                raise
            task.uncancel()
            return result
        finally:
            self.current_task = None
            self.idle_since = time.monotonic()

    def interrupt(self) -> bool:
        task = self.current_task
        if task is None:
            return False
        self.current_task = None
        return task.cancel()


class SessionManager:
    def __init__(self, runs_dir: str | Path = "runs/web"):
        self._root = Path(runs_dir).absolute()
        self._sessions: dict[str, WebSession] = {}
        self._reserved: set[str] = set()

    def _saved_session(self, session_id: str) -> tuple[Path, int]:
        directory = self._root / session_id
        if not re.fullmatch(r"[0-9a-f]{32}", session_id) or directory.is_symlink():
            raise KeyError(session_id)
        try:
            info = (directory / "events.jsonl").lstat()
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise KeyError(session_id) from exc
        if not stat.S_ISREG(info.st_mode):
            raise KeyError(session_id)
        return directory, info.st_mtime_ns

    def _load(self, session_id: str) -> TraceSession:
        try:
            directory, _ = self._saved_session(session_id)
            return TraceSession.load(directory)
        except FileNotFoundError as exc:
            raise KeyError(session_id) from exc
        except (OSError, ValueError) as exc:
            raise SessionHistoryError(session_id) from exc

    def list_sessions(self) -> list[str]:
        saved = []
        if not self._root.is_dir():
            return list(self._sessions)
        for key in os.listdir(self._root):
            if key in self._sessions:
                continue
            try:
                _, modified = self._saved_session(key)
            except (KeyError, OSError):
                continue
            saved.append((modified, key))
        # The Web client reverses this list to display new sessions first.
        return [key for _, key in sorted(saved)] + list(self._sessions)

    @staticmethod
    def _save_title(trace: TraceSession, title: str) -> None:
        try:
            trace.update_metadata(title=title)
        except (OSError, ValueError):
            logger.exception("Failed to save title for session %s", trace.session_id)

    async def title(self, session_id: str) -> str:
        session = self._sessions.get(session_id)
        try:
            directory = session.trace.session_dir if session else self._saved_session(session_id)[0]
            metadata = await asyncio.to_thread(TraceSession.read_metadata, directory)
        except (OSError, ValueError) as exc:
            raise SessionHistoryError(session_id) from exc
        title = metadata.get("title")
        if isinstance(title, str):
            return title

        # Older sessions have only an event log. Loading it must not open an Agent.
        trace, busy = await self._trace(session_id)
        for event in trace.history:
            if isinstance(event, UserMessage) and event.source == "user":
                title = event.content[:TITLE_LENGTH]
                if not busy:
                    self._save_title(trace, title)
                return title
        return ""

    async def _trace(self, session_id: str) -> tuple[TraceSession, bool]:
        session = self._sessions.get(session_id)
        if session is None:
            trace = await asyncio.to_thread(self._load, session_id)
            session = self._sessions.get(session_id)
            if session is None:
                return trace, session_id in self._reserved
        return session.trace, session.closing or session.trace.run_lock.locked()

    async def history(self, session_id: str) -> tuple[tuple[Event, ...], bool]:
        trace, busy = await self._trace(session_id)
        return trace.history, busy

    async def _open(self, trace: TraceSession | None = None) -> WebSession:
        config = AgentConfig.from_env()
        async with AsyncExitStack() as stack:
            agent = await stack.enter_async_context(open_search_agent(config))
            if trace is None:
                trace = TraceSession.create(self._root)
            session = WebSession(agent, trace, stack.pop_all())
            self._sessions[trace.session_id] = session
            return session

    async def create(self) -> str:
        session = await self._open()
        return session.trace.session_id

    def get(self, session_id: str) -> WebSession:
        return self._sessions[session_id]

    @contextmanager
    def _reserve(self, session_id: str):
        if session_id in self._reserved:
            raise SessionBusyError("Session is opening or being deleted")
        self._reserved.add(session_id)
        try:
            yield
        finally:
            self._reserved.remove(session_id)

    def can_interrupt(self, session_id: str) -> bool:
        session = self._sessions.get(session_id)
        return session is not None and session.current_task is not None

    def interrupt(self, session_id: str) -> bool:
        if session_id in self._reserved:
            raise SessionBusyError("Session is opening or being deleted")
        session = self._sessions.get(session_id)
        if session is None:
            self._saved_session(session_id)
            return False
        return session.interrupt()

    async def run(self, session_id: str, message: str) -> RunFinished:
        session = self._sessions.get(session_id)
        if session is None:
            with self._reserve(session_id):
                trace = await asyncio.to_thread(self._load, session_id)
                session = await self._open(trace)
        first_run = not session.trace.history
        result = await session.run(message)
        if first_run:
            self._save_title(session.trace, message[:TITLE_LENGTH])
        if result.status == "interrupted":
            # Cancellation during Python execution invalidates the sandbox.
            await self.close(session_id)
        return result

    async def delete(self, session_id: str) -> None:
        with self._reserve(session_id):
            session = self._sessions.get(session_id)
            if session is None:
                directory, _ = self._saved_session(session_id)
            else:
                # A new session has no events.jsonl until its first message.
                directory = session.trace.session_dir
                await self.close(session_id)

            # A cancelled request cannot stop a worker thread mid-deletion.
            removal = asyncio.create_task(asyncio.to_thread(shutil.rmtree, directory))
            try:
                await asyncio.shield(removal)
            except asyncio.CancelledError:
                await removal
                raise

    async def close(self, session_id: str, *, wait: bool = False) -> None:
        session = self._sessions.get(session_id)
        if session is None:
            return
        if not wait and session.trace.run_lock.locked():
            raise SessionBusyError("Session is closing or busy")
        async with session.trace.run_lock:
            if session.closing:
                return
            session.closing = True
            try:
                await session.resources.aclose()
            finally:
                del self._sessions[session_id]

    async def close_idle(self, timeout: float) -> None:
        cutoff = time.monotonic() - timeout
        for session_id in list(self._sessions):
            session = self._sessions.get(session_id)
            if session is None or session.idle_since > cutoff:
                continue
            try:
                await self.close(session_id)
            except SessionBusyError:
                continue
            except Exception:
                logger.exception("Failed to close idle session %s", session_id)

    async def close_all(self) -> None:
        async with asyncio.TaskGroup() as group:
            for session_id in list(self._sessions):
                group.create_task(self.close(session_id, wait=True))
