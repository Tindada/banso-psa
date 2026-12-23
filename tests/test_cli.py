import argparse

import pytest

from agent_core.cli.common import print_summary, run_cli
from agent_core.summary import RunSummary


@pytest.mark.parametrize("status,code", [
    ("completed", 0), ("failed", 1), ("max_steps", 1),
])
def test_cli_exit_status(status, code, capsys, tmp_path):
    summary = RunSummary(run_id="test", task="read", model="fake", status=status)
    assert print_summary(summary, tmp_path) == code
    output = capsys.readouterr().out
    assert status in output and str(tmp_path) in output


def test_cli_keyboard_interrupt_exits_with_130(monkeypatch):
    async def interrupted(args):
        raise KeyboardInterrupt

    monkeypatch.setattr("sys.argv", ["agent"])
    with pytest.raises(SystemExit) as exc:
        run_cli(argparse.ArgumentParser(), interrupted)
    assert exc.value.code == 130
