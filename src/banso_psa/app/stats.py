from collections.abc import Iterable

from banso_psa.core.models import Event, RunFinished, StepRecord


def run_stats(history: Iterable[Event], result: RunFinished) -> dict[str, int | float]:
    usage = [
        event.usage for event in history
        if isinstance(event, StepRecord) and event.run_id == result.run_id
    ]
    return {
        "steps": len(usage),
        "prompt_tokens": sum(u.prompt_tokens for u in usage),
        "completion_tokens": sum(u.completion_tokens for u in usage),
        "cached_tokens": sum(u.cached_tokens for u in usage),
        "cost_usd": sum(u.cost_usd for u in usage),
        "duration_s": result.duration_s,
    }
