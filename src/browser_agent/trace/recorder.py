from __future__ import annotations

import asyncio
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from browser_agent.models import (
    LLMResponse,
    Observation,
    RunSummary,
    StepRecord,
    ToolResult,
)


class StepSpan:
    """Inner async context manager for per-step timing, collection, and JSONL persistence."""

    def __init__(self, run: TraceRun, step_idx: int) -> None:
        self.run = run
        self.record = StepRecord(step=step_idx)
        self._start = 0.0

    def record_observation(self, obs: Observation) -> None:
        self.record.observation = obs

    def record_llm(self, response: LLMResponse) -> None:
        self.record.assistant_content = response.content
        self.record.reasoning_content = response.reasoning_content
        self.record.tool_calls = list(response.tool_calls)
        self.record.usage = response.usage
        self.run.total_prompt_tokens += response.usage.prompt_tokens
        self.run.total_completion_tokens += response.usage.completion_tokens
        self.run.total_cached_tokens += response.usage.cached_tokens
        self.run.total_cost_usd += response.usage.cost_usd

    def record_tool_results(self, results: list[ToolResult]) -> None:
        # Exclude full observation_after from trajectory JSONL to keep logs compact
        self.record.tool_results = [
            r.model_copy(update={"observation_after": None}) for r in results
        ]

    async def __aenter__(self) -> StepSpan:
        self._start = time.perf_counter()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.record.latency_ms = round((time.perf_counter() - self._start) * 1000, 2)
        if exc_val is not None:
            self.record.fatal_error = f"{exc_type.__name__}: {exc_val}"

        # Write synchronously so CancelledError / Ctrl+C cannot abort trace persistence
        self.run._append_step(self.record)
        self.run.steps_count += 1
        # Never swallow exceptions inside a step; let TraceRun handle top-level fallback
        return False


class TraceRun:
    """Outer async context manager for run lifecycle, aggregation, and top-level error fallback."""

    def __init__(
        self,
        task: str,
        model: str,
        base_dir: str | Path = "runs",
        swallow_errors: bool = False,
    ) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        short_id = uuid.uuid4().hex[:6]
        self.run_id = f"{ts}_{short_id}"
        self.task = task
        self.model = model
        self.run_dir = Path(base_dir) / self.run_id
        self.swallow_errors = swallow_errors

        self.status: str = "failed"
        self.success: bool = False
        self.final_answer: str | None = None
        self.error: str | None = None
        self.steps_count: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_cached_tokens: int = 0
        self.total_cost_usd: float = 0.0
        self.summary: RunSummary | None = None
        self._start: float = 0.0

    def step(self, step_idx: int) -> StepSpan:
        return StepSpan(self, step_idx)

    def mark_done(self, answer: str, success: bool = True) -> None:
        self.status = "completed"
        self.success = success
        self.final_answer = answer

    def mark_max_steps(self) -> None:
        self.status = "max_steps"
        self.success = False
        self.error = "Reached max_steps without calling done"

    def _append_step(self, record: StepRecord) -> None:
        trajectory_path = self.run_dir / "trajectory.jsonl"
        with trajectory_path.open("a", encoding="utf-8") as f:
            f.write(record.model_dump_json() + "\n")

    def _write_summary(self, summary: RunSummary) -> None:
        summary_path = self.run_dir / "summary.json"
        summary_path.write_text(
            summary.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

    async def __aenter__(self) -> TraceRun:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._start = time.perf_counter()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type is None:
            if self.status not in ("completed", "max_steps"):
                self.status = "completed"
        elif issubclass(exc_type, (asyncio.CancelledError, KeyboardInterrupt)):
            self.status = "interrupted"
            self.success = False
            self.error = exc_type.__name__
        else:
            self.status = "failed"
            self.success = False
            tb_tail = "".join(traceback.format_exception(exc_type, exc_val, exc_tb)[-3:])
            self.error = f"{exc_type.__name__}: {exc_val}\n{tb_tail.strip()}"

        self.summary = RunSummary(
            run_id=self.run_id,
            task=self.task,
            model=self.model,
            status=self.status,  # type: ignore[arg-type]
            success=self.success,
            final_answer=self.final_answer,
            error=self.error,
            steps=self.steps_count,
            total_prompt_tokens=self.total_prompt_tokens,
            total_completion_tokens=self.total_completion_tokens,
            total_cached_tokens=self.total_cached_tokens,
            total_cost_usd=round(self.total_cost_usd, 6),
            duration_s=round(time.perf_counter() - self._start, 2),
            run_dir=str(self.run_dir),
        )
        # Write synchronously so CancelledError / Ctrl+C cannot abort summary persistence
        self._write_summary(self.summary)

        if self.swallow_errors and exc_type is not None and issubclass(exc_type, Exception):
            return True
        return False
