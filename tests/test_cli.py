import argparse
from pathlib import Path

import pytest

from banso_psa.app.cli.common import print_result, run_cli
from banso_psa.core.models import RunFinished, StepRecord, UsageStats
from banso_psa.core.trace import TraceSession


@pytest.mark.parametrize("status,code", [
    ("completed", 0), ("failed", 1), ("max_steps", 1),
])
def test_cli_exit_status(status, code, capsys, tmp_path):
    session = TraceSession.create(tmp_path)
    result = RunFinished(run_id="test", status=status, duration_s=1)
    assert print_result(result, session) == code
    output = capsys.readouterr().out
    assert status in output and str(session.session_dir) in output


def test_cli_prints_current_run_usage_and_delivered_answer(tmp_path, capsys):
    session = TraceSession.create(tmp_path)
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


@pytest.mark.parametrize("mode,ending", [("search", "/exit\nignored\n"), ("browser", "")])
def test_chat_shares_session_and_continues_after_step_limit(mode, ending, tmp_path, monkeypatch, capsys):
    from contextlib import asynccontextmanager
    from io import StringIO

    from banso_psa.app.cli import chat
    from banso_psa.core import Agent, Executor
    from banso_psa.core.models import LLMResponse, ToolCall, UserMessage
    from banso_psa.core.trace import read_events
    from .fakes import FakeLLM, FakeProvider

    llm = FakeLLM([
        LLMResponse(tool_calls=[ToolCall(id="1", name="echo", arguments={})]),
        LLMResponse(content="done"),
    ])

    @asynccontextmanager
    async def open_agent(config, max_steps, **kwargs):
        assert kwargs == ({"headless": True} if mode == "browser" else {})
        yield Agent(Executor([FakeProvider()]), llm, max_steps=max_steps)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("banso_psa.app.env.load_dotenv", lambda: None)
    if mode == "search":
        for tool in ("SEARCH", "FETCH"):
            monkeypatch.setenv(f"{tool}_PROVIDER", "deepseek")
            monkeypatch.setenv(f"{tool}_API_KEY", "key")
    monkeypatch.setattr(chat, f"open_{mode}_agent", open_agent)
    monkeypatch.setenv("LLM_MODEL", "fake")
    args = ["agent-chat", "--max-steps", "1"]
    if mode == "browser":
        args.extend(["browser", "--url", "https://example.org", "--headless"])
    monkeypatch.setattr("sys.argv", args)
    monkeypatch.setattr("sys.stdin", StringIO("\nfirst\ncontinue\n" + ending))
    with pytest.raises(SystemExit) as exc:
        chat.main()
    assert exc.value.code == 0
    output = capsys.readouterr()
    assert output.out == "done\n"
    log, = Path("runs/cli").glob("*/events.jsonl")
    assert "max_steps" in output.err and output.err.count(str(log.parent)) == 1
    first = "first\n\nStarting URL: https://example.org" if mode == "browser" else "first"
    assert [e.content for e in read_events(log) if isinstance(e, UserMessage)] == [first, "continue"]
