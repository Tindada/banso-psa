import argparse

import pytest

from agent_app.cli.common import print_result, run_cli
from agent_core.models import RunFinished, StepRecord, UsageStats
from agent_core.trace import TraceSession


@pytest.mark.parametrize("status,code", [
    ("completed", 0), ("failed", 1), ("max_steps", 1),
])
def test_cli_exit_status(status, code, capsys, tmp_path):
    session = TraceSession(tmp_path)
    result = RunFinished(run_id="test", status=status, duration_s=1)
    assert print_result(result, session) == code
    output = capsys.readouterr().out
    assert status in output and str(session.session_dir) in output


def test_cli_prints_current_run_usage_and_delivered_answer(tmp_path, capsys):
    session = TraceSession(tmp_path)
    session.append(StepRecord(run_id="old", step=1, usage=UsageStats(prompt_tokens=100)))
    session.append(StepRecord(run_id="a", step=1, usage=UsageStats(prompt_tokens=5, cached_tokens=3, cost_usd=0.125)))
    session.append(StepRecord(run_id="a", step=2, assistant_content="original", usage=UsageStats(completion_tokens=3)))
    result = RunFinished(run_id="a", status="completed", final_answer="edited", duration_s=1)
    print_result(result, session)
    output = capsys.readouterr().out
    assert "Answer : edited" in output
    assert "steps=2, tokens=8 (cached=3), cost=$0.12500" in output


def test_cli_keyboard_interrupt_exits_with_130(monkeypatch):
    async def interrupted(args):
        raise KeyboardInterrupt

    monkeypatch.setattr("sys.argv", ["agent"])
    with pytest.raises(SystemExit) as exc:
        run_cli(argparse.ArgumentParser(), interrupted)
    assert exc.value.code == 130
