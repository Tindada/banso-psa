from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

from browser_agent.browser.base import BrowserBackend
from browser_agent.context.builder import ContextBuilder, SimpleContextBuilder
from browser_agent.core.executor import execute_batch, get_tools
from browser_agent.llm.client import LLMClient
from browser_agent.models import (
    Observation,
    RunSummary,
    StepRecord,
    ToolCall,
)
from browser_agent.trace.recorder import TraceRun

DEFAULT_MAX_STEPS = 20


class BrowserAgent:
    """Coordinate observation, model calls, and batch execution within a trace run."""

    def __init__(
        self,
        browser: BrowserBackend,
        llm: LLMClient,
        context_builder: ContextBuilder | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        runs_dir: str | Path = "runs",
        on_step: Callable[[StepRecord], None] | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.browser = browser
        self.llm = llm
        self.context_builder = context_builder or SimpleContextBuilder()
        self.max_steps = max_steps
        self.runs_dir = runs_dir
        self.on_step = on_step

    async def run(self, task: str, start_url: str | None = None) -> RunSummary:
        init_error_obs: Observation | None = None

        async with TraceRun(
            task=task,
            model=self.llm.model,
            base_dir=self.runs_dir,
            swallow_errors=True,
        ) as trace_run:
            tools = get_tools(self.browser)
            if start_url:
                init_res = await self.browser.execute(
                    ToolCall(
                        id="init_goto",
                        name="goto",
                        arguments={"url": start_url},
                    )
                )
                if not init_res.ok:
                    init_error_obs = Observation(
                        snapshot=f"[Initial navigation to {start_url} failed: {init_res.content}]",
                    )

            for step_idx in range(1, self.max_steps + 1):
                async with trace_run.step(step_idx) as step:
                    if init_error_obs is not None:
                        obs = init_error_obs
                        init_error_obs = None
                    else:
                        obs = await self.browser.observe()
                    step.record_observation(obs)

                    messages = self.context_builder.build(task, trace_run.history, obs)
                    response = await self.llm.complete(messages, tools)
                    step.record_llm(response)

                    execution = await execute_batch(
                        self.browser, response.tool_calls, current_url=obs.url
                    )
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
