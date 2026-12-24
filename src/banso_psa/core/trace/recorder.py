from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from pathlib import Path

from pydantic import TypeAdapter

from banso_psa.core.models import Event, LLMResponse, RunFinished, StepRecord, ToolResult, utc_timestamp

_EVENT = TypeAdapter(Event)


class TraceWriteError(RuntimeError):
    """The session log can no longer be safely extended."""


def read_events(path: str | Path) -> tuple[Event, ...]:
    events = []
    with Path(path).open("rb") as stream:
        for line in stream:
            events.append(_EVENT.validate_json(line))
            if not line.endswith(b"\n"):
                raise ValueError(f"Missing trailing newline in {path}")
    return tuple(events)


class TraceSession:
    """Own one ordered event log and serialize complete runs within it."""

    def __init__(self, session_dir: Path, events: list[Event]) -> None:
        self.session_dir = session_dir
        self.session_id = session_dir.name
        self.path = self.session_dir / "events.jsonl"
        self.run_lock = asyncio.Lock()
        self._events = events
        self._broken = False

    @classmethod
    def create(cls, base_dir: str | Path = "runs") -> TraceSession:
        session_dir = Path(base_dir) / uuid.uuid4().hex
        session_dir.mkdir(parents=True)
        return cls(session_dir, [])

    @classmethod
    def load(cls, session_dir: str | Path) -> TraceSession:
        """Resume a log with no other active writer. Leave incomplete runs on disk."""
        directory = Path(session_dir).absolute()
        events = read_events(directory / "events.jsonl")
        finished = {event.run_id for event in events if isinstance(event, RunFinished)}
        return cls(directory, [event for event in events if event.run_id in finished])

    @staticmethod
    def read_metadata(session_dir: str | Path) -> dict[str, object]:
        path = Path(session_dir) / "metadata.json"
        if path.is_symlink():
            raise ValueError(f"Unexpected metadata symlink: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object in {path}")
        return data

    def update_metadata(self, **fields: object) -> None:
        """Merge fields and atomically replace the file under the single-writer model."""
        data = self.read_metadata(self.session_dir)
        data.update(fields)
        path = self.session_dir / "metadata.json"
        tmp = path.with_name(f".metadata-{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    @property
    def history(self) -> tuple[Event, ...]:
        """Share committed events. Treat nested arguments and metadata as read-only."""
        return tuple(self._events)

    def append(self, event: Event) -> None:
        if self._broken:
            raise TraceWriteError(f"Cannot extend failed trace {self.path}")
        try:
            line = _EVENT.dump_json(event)
            with self.path.open("ab") as stream:
                stream.write(line + b"\n")
            self._events.append(event)
        except Exception as exc:
            self._broken = True
            raise TraceWriteError(f"Cannot record event in {self.path}: {exc}") from exc

    def step(self, run_id: str, step_idx: int) -> StepSpan:
        return StepSpan(self, run_id, step_idx)


class StepSpan:
    """Collect one step and commit a detached snapshot, including partial failures."""

    def __init__(self, session: TraceSession, run_id: str, step_idx: int) -> None:
        self.session = session
        self.run_id = run_id
        self.step_idx = step_idx
        self.record: StepRecord | None = None
        self._response: LLMResponse | None = None
        self._results: list[ToolResult] = []

    def record_llm(self, response: LLMResponse) -> None:
        self._response = response

    def record_tool_result(self, result: ToolResult) -> None:
        self._results.append(result)

    async def __aenter__(self) -> StepSpan:
        self._timestamp = utc_timestamp()
        self._start = time.perf_counter()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        response = self._response or LLMResponse()
        record = StepRecord(
            run_id=self.run_id,
            step=self.step_idx,
            timestamp=self._timestamp,
            assistant_content=response.content,
            reasoning_content=response.reasoning_content,
            tool_calls=tuple(response.tool_calls),
            tool_results=tuple(self._results),
            usage=response.usage,
            latency_ms=round((time.perf_counter() - self._start) * 1000, 2),
            fatal_error=f"{exc_type.__name__}: {exc_val}" if exc_val is not None else None,
        ).model_copy(deep=True)
        self.session.append(record)
        self.record = record
