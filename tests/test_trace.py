from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from browser_agent.trace import TraceRun
from browser_agent.models import LLMResponse, StepRecord, UsageStats


async def test_history_commit_and_cancellation(tmp_path: Path) -> None:
    run = TraceRun("test", "fake", tmp_path, swallow_errors=True)
    with pytest.raises(asyncio.CancelledError):
        async with run:
            async with run.step(1) as first:
                first.record_llm(LLMResponse(usage=UsageStats(prompt_tokens=5, cost_usd=0.125)))
                assert run.history == []
            async with run.step(2) as second:
                assert run.history == [first.record]
                second.record_llm(LLMResponse(usage=UsageStats(completion_tokens=3, cached_tokens=2)))
                raise asyncio.CancelledError()
    assert run.summary and run.summary.status == "interrupted"
    assert run.summary.steps == 2
    assert run.summary.total_prompt_tokens == 5 and run.summary.total_completion_tokens == 3
    assert run.summary.total_cached_tokens == 2 and run.summary.total_cost_usd == 0.125
    lines = (run.run_dir / "trajectory.jsonl").read_text().splitlines()
    assert [StepRecord.model_validate_json(line) for line in lines] == run.history
    assert run.history[-1].fatal_error.startswith("CancelledError")


async def test_fatal_error_takes_precedence_over_completion(tmp_path: Path) -> None:
    async with TraceRun("test", "fake", tmp_path, swallow_errors=True) as run:
        run.mark_done("answer")
        raise RuntimeError("failure after completion")

    assert run.summary and run.summary.status == "failed"
    assert "failure after completion" in run.summary.error
