from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable

from pydantic import ValidationError

from browser_agent.browser.base import BrowserBackend
from browser_agent.browser.tools import CONTEXT_SWITCH_TOOLS, DoneArgs, get_openai_tools
from browser_agent.context.builder import ContextBuilder, SimpleContextBuilder
from browser_agent.llm.client import LLMClient
from browser_agent.models import (
    Observation,
    RunSummary,
    StepRecord,
    ToolCall,
    ToolResult,
)
from browser_agent.trace.recorder import TraceRun


class BrowserAgent:
    """Thin main loop following standard multi-tool-call protocol with state-change circuit breaking."""

    def __init__(
        self,
        browser: BrowserBackend,
        llm: LLMClient,
        context_builder: ContextBuilder | None = None,
        max_steps: int = 20,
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
        self._tools = get_openai_tools()

    async def run(self, task: str, start_url: str | None = None) -> RunSummary:
        history: list[StepRecord] = []
        init_error_obs: Observation | None = None

        async with TraceRun(
            task=task,
            model=self.llm.model,
            base_dir=self.runs_dir,
            swallow_errors=True,
        ) as trace_run:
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

            done_called = False
            for step_idx in range(1, self.max_steps + 1):
                async with trace_run.step(step_idx) as step:
                    if init_error_obs is not None:
                        obs = init_error_obs
                        init_error_obs = None
                    else:
                        obs = await self.browser.observe()
                    step.record_observation(obs)

                    messages = self.context_builder.build(task, history, obs)
                    response = await self.llm.complete(messages, self._tools)
                    step.record_llm(response)

                    if not response.tool_calls:
                        step.record_tool_results([])
                        history.append(step.record)
                    else:
                        results: list[ToolResult] = []
                        aborted_reason: str | None = None
                        current_url = obs.url

                        for tc in response.tool_calls:
                            if aborted_reason is not None:
                                results.append(
                                    ToolResult(
                                        tool_call_id=tc.id,
                                        name=tc.name,
                                        ok=False,
                                        skipped=True,
                                        content=f"Skipped: {aborted_reason}",
                                    )
                                )
                                continue

                            if tc.name == "done":
                                if tc.parse_error:
                                    results.append(
                                        ToolResult(
                                            tool_call_id=tc.id,
                                            name=tc.name,
                                            ok=False,
                                            content=f"Invalid done arguments: {tc.parse_error}",
                                        )
                                    )
                                    aborted_reason = "previous action failed"
                                    continue

                                try:
                                    done_args = DoneArgs.model_validate(tc.arguments)
                                except ValidationError as exc:
                                    results.append(
                                        ToolResult(
                                            tool_call_id=tc.id,
                                            name=tc.name,
                                            ok=False,
                                            content=f"Invalid done arguments: {exc}",
                                        )
                                    )
                                    aborted_reason = "previous action failed"
                                    continue

                                trace_run.mark_done(
                                    answer=done_args.answer,
                                    success=done_args.success,
                                )
                                results.append(
                                    ToolResult(
                                        tool_call_id=tc.id,
                                        name=tc.name,
                                        ok=True,
                                        content="Task completed.",
                                    )
                                )
                                done_called = True
                                aborted_reason = "task already marked done"
                                continue

                            res = await self.browser.execute(tc)
                            results.append(res)

                            if not res.ok:
                                aborted_reason = "previous action failed"
                            elif tc.name in CONTEXT_SWITCH_TOOLS:
                                aborted_reason = (
                                    f"'{tc.name}' changed page context; "
                                    "observe updated page before further actions"
                                )
                            elif res.url_after and res.url_after != current_url:
                                aborted_reason = (
                                    f"page navigated from {current_url or '(blank)'} to {res.url_after}; "
                                    "observe updated page before further actions"
                                )

                        step.record_tool_results(results)
                        history.append(step.record)

                if self.on_step:
                    try:
                        self.on_step(step.record)
                    except Exception as exc:
                        print(f"[on_step callback error] {exc}", file=sys.stderr)

                if done_called:
                    break

            if not done_called:
                trace_run.mark_max_steps()

        assert trace_run.summary is not None
        return trace_run.summary
