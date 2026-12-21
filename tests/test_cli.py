import pytest

from agent_core.cli.common import print_summary
from agent_core.models import RunSummary


@pytest.mark.parametrize("status,code", [
    ("completed", 0), ("failed", 1), ("max_steps", 1), ("interrupted", 130),
])
def test_cli_exit_status(status, code, capsys):
    summary = RunSummary(run_id="test", task="read", model="fake", status=status)
    assert print_summary(summary) == code
    assert status in capsys.readouterr().out
