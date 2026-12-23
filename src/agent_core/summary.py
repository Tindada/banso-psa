"""Per-run reporting over a session event stream."""

from collections.abc import Sequence

from pydantic import BaseModel

from .models import Event, RunFinished, RunStarted, RunStatus, StepRecord, UserMessage


class RunSummary(BaseModel):
    run_id: str
    task: str
    model: str
    status: RunStatus
    final_answer: str | None = None
    error: str | None = None
    steps: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cached_tokens: int = 0
    total_cost_usd: float = 0.0
    duration_s: float = 0.0


def summarize(history: Sequence[Event], run_id: str) -> RunSummary:
    events = [event for event in history if event.run_id == run_id]
    match events:
        case [UserMessage(content=task), RunStarted(model=model), *steps, RunFinished() as end]:
            if not all(isinstance(step, StepRecord) for step in steps):
                raise ValueError(f"Invalid steps for run {run_id}")
        case _:
            raise ValueError(f"Missing or incomplete run {run_id}")

    return RunSummary(
        run_id=run_id, task=task, model=model, status=end.status,
        final_answer=end.final_answer, error=end.error, duration_s=end.duration_s,
        steps=len(steps),
        total_prompt_tokens=sum(s.usage.prompt_tokens for s in steps),
        total_completion_tokens=sum(s.usage.completion_tokens for s in steps),
        total_cached_tokens=sum(s.usage.cached_tokens for s in steps),
        total_cost_usd=round(sum(s.usage.cost_usd for s in steps), 6),
    )
