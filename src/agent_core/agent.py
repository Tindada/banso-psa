from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from agent_core.context.builder import ContextBuilder, SimpleContextBuilder
from agent_core.executor import Executor
from agent_core.models import (
    RunSummary,
    StepRecord,
)
from agent_core.trace.recorder import TraceRun

if TYPE_CHECKING:
    from agent_core.llm.client import LLMClient

DEFAULT_MAX_STEPS = 20


class Agent:
    """Coordinate model calls and batch execution within a trace run."""

    def __init__(
        self,
        executor: Executor,
        llm: LLMClient,
        context_builder: ContextBuilder | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        runs_dir: str | Path = "runs",
        on_step: Callable[[StepRecord], None] | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.executor = executor
        self.llm = llm
        self.context_builder = context_builder or SimpleContextBuilder()
        self.max_steps = max_steps
        self.runs_dir = runs_dir
        self.on_step = on_step

    async def run(self, task: str) -> RunSummary:
        async with TraceRun(
            task=task,
            model=self.llm.model,
            base_dir=self.runs_dir,
            swallow_errors=True,
        ) as trace_run:
            tools = self.executor.tools()
            for step_idx in range(1, self.max_steps + 1):
                async with trace_run.step(step_idx) as step:
                    messages = self.context_builder.build(task, trace_run.history)
                    response = await self.llm.complete(messages, tools)
                    step.record_llm(response)

                    execution = await self.executor.execute_batch(response.tool_calls)
                    step.record_tool_results(execution.results)
                    if execution.status == "error":
                        assert execution.error is not None
                        raise execution.error

                if self.on_step:
                    try:
                        self.on_step(step.record.model_copy(deep=True))
                    except Exception as exc:
                        print(f"[on_step callback error] {exc}", file=sys.stderr)

                if execution.status == "done":
                    assert execution.answer is not None
                    trace_run.mark_done(execution.answer)
                    break
            else:
                trace_run.mark_max_steps()

        assert trace_run.summary is not None
        return trace_run.summary
