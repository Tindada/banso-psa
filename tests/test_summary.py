import pytest

from agent_core.context.builder import SimpleContextBuilder
from agent_core.models import RunFinished, RunStarted, StepRecord, UsageStats, UserMessage
from agent_core.summary import summarize


def test_usage_is_aggregated_only_within_each_run():
    events = [
        UserMessage(run_id="a", content="start"),
        RunStarted(run_id="a", model="fake"),
        StepRecord(run_id="a", step=1, usage=UsageStats(prompt_tokens=5, cached_tokens=3, cost_usd=0.125)),
        StepRecord(run_id="a", step=2, usage=UsageStats(prompt_tokens=2, completion_tokens=3)),
        RunFinished(run_id="a", status="max_steps", duration_s=1),
        UserMessage(run_id="b", content="continue"),
        RunStarted(run_id="b", model="fake"),
        StepRecord(run_id="b", step=1, usage=UsageStats(completion_tokens=8)),
        RunFinished(run_id="b", status="completed", final_answer="done", duration_s=2),
    ]
    a = summarize(events, "a")
    b = summarize(events, "b")
    assert (a.status, a.steps, a.total_prompt_tokens, a.total_completion_tokens) == ("max_steps", 2, 7, 3)
    assert (a.total_cached_tokens, a.total_cost_usd) == (3, 0.125)
    assert (b.status, b.steps, b.total_prompt_tokens, b.total_completion_tokens) == ("completed", 1, 0, 8)
    assert (b.total_cached_tokens, b.total_cost_usd) == (0, 0)


def test_incomplete_run_has_no_summary():
    events = [UserMessage(run_id="a", content="start"), RunStarted(run_id="a", model="fake")]
    with pytest.raises(ValueError, match="incomplete"):
        summarize(events, "a")


def test_summary_uses_delivered_answer_while_context_replays_model_reply():
    events = [
        UserMessage(run_id="a", content="start"),
        RunStarted(run_id="a", model="fake"),
        StepRecord(run_id="a", step=1, assistant_content="original"),
        RunFinished(run_id="a", status="completed", final_answer="edited", duration_s=1),
    ]
    assert summarize(events, "a").final_answer == "edited"
    assert SimpleContextBuilder().build(events)[1:] == [
        {"role": "user", "content": "Task: start"},
        {"role": "assistant", "content": "original"},
    ]
