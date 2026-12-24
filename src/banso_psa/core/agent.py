from __future__ import annotations

import asyncio
import sys
import time
import traceback
import uuid
from typing import TYPE_CHECKING, Callable

from banso_psa.core.context.builder import ContextBuilder, SimpleContextBuilder
from banso_psa.core.executor import Executor
from banso_psa.core.models import RunFinished, RunStarted, RunStatus, StepRecord, UserMessage
from banso_psa.core.trace import TraceSession, TraceWriteError

if TYPE_CHECKING:
    from banso_psa.core.llm.client import LLMClient

DEFAULT_MAX_STEPS = 20


class Agent:
    """Coordinate model calls and batch execution within a trace run."""

    def __init__(
        self,
        executor: Executor,
        llm: LLMClient,
        context_builder: ContextBuilder | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        on_step: Callable[[StepRecord], None] | None = None,
        resume_notice: str | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.executor = executor
        self.llm = llm
        self.context_builder = context_builder or SimpleContextBuilder()
        self.max_steps = max_steps
        self.on_step = on_step
        self._resume_notice = resume_notice

    async def run(self, task: str, session: TraceSession) -> RunFinished:
        async with session.run_lock:
            run_id = uuid.uuid4().hex
            start = time.perf_counter()
            if self._resume_notice:
                if session.history:
                    session.append(UserMessage(run_id=run_id, content=self._resume_notice, source="app"))
                self._resume_notice = None
            session.append(UserMessage(run_id=run_id, content=task))
            session.append(RunStarted(run_id=run_id, model=self.llm.model))

            def finish(status: RunStatus, *, answer: str | None = None, error: str | None = None) -> RunFinished:
                event = RunFinished(
                    run_id=run_id, status=status, final_answer=answer, error=error,
                    duration_s=round(time.perf_counter() - start, 2),
                )
                session.append(event)
                return event

            try:
                answer = await self._execute(session, run_id)
            except TraceWriteError:
                raise
            except (asyncio.CancelledError, KeyboardInterrupt) as exc:
                finish("interrupted", error=type(exc).__name__)
                raise
            except Exception as exc:
                frames = "".join(traceback.format_tb(exc.__traceback__, limit=-2))
                return finish("failed", error=f"{type(exc).__name__}: {exc}\n{frames}".rstrip())

            if answer is None:
                return finish("max_steps", error="Reached max_steps before a tool-free reply")
            return finish("completed", answer=answer)

    async def _execute(self, session: TraceSession, run_id: str) -> str | None:
        tools = self.executor.tools()
        for step_idx in range(1, self.max_steps + 1):
            async with session.step(run_id, step_idx) as step:
                messages = self.context_builder.build(session.history)
                response = await self.llm.complete(messages, tools)
                step.record_llm(response)

                async for result in self.executor.execute_batch(response.tool_calls):
                    step.record_tool_result(result)

            if self.on_step:
                assert step.record is not None
                try:
                    self.on_step(step.record)
                except Exception as exc:
                    print(f"[on_step callback error] {exc}", file=sys.stderr)

            if not response.tool_calls:
                return response.content or ""
        return None
