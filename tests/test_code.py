import asyncio
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("pydantic_monty")

from agent_core.agent import Agent
from agent_core.executor import Executor
from agent_core.models import LLMResponse, ToolCall
from agent_core.plugins.code.provider import CodeToolProvider
from agent_core.plugins.code.runtime import MAX_OUTPUT, MontyRuntime

from .fakes import FakeLLM


def call(code, id="1"):
    return ToolCall(id=id, name="exec", arguments={"code": code})


async def test_agent_reuses_pages_but_replays_only_stdout(tmp_path):
    started = []
    ready = asyncio.Event()

    async def fetch(url):
        started.append(url)
        if len(started) == 2:
            ready.set()
        await asyncio.wait_for(ready.wait(), timeout=2)
        return f"private-{url}"

    llm = FakeLLM([
        LLMResponse(tool_calls=[call(
            'import asyncio\npages = await asyncio.gather(fetch("a"), fetch("b"))\n'
            'print(len(pages))\npages'
        )]),
        LLMResponse(tool_calls=[call('print("source", pages[1][-1], sep="=", end="")', "2")]),
        LLMResponse(content="done"),
    ])
    async with MontyRuntime.open({"fetch": fetch}) as runtime:
        executor = Executor([CodeToolProvider(runtime)])
        assert [t["function"]["name"] for t in executor.tools()] == ["exec"]
        summary = await Agent(executor, llm, runs_dir=tmp_path).run("task")
    assert summary.status == "completed"
    assert [m["content"] for m in llm.seen_messages[-1] if m["role"] == "tool"] == [
        "2\n", "source=b",
    ]
    async with MontyRuntime.open() as other:
        ok, msg = await other.execute("print(pages)")
        assert not ok and "NameError" in msg


async def test_output_budget_per_exec():
    async with MontyRuntime.open() as runtime:
        ok, output = await runtime.execute(f'page = "字" * {MAX_OUTPUT} + "end"\nprint(page[:-3], end="")')
        assert ok and output == "字" * MAX_OUTPUT
        ok, output = await runtime.execute('print("ab")\nprint(page)\nprint("again")')
        assert ok and output[:MAX_OUTPUT] == "ab\n" + "字" * (MAX_OUTPUT - 3)
        assert output[MAX_OUTPUT:].count("truncated") == 1 and "again" not in output
        assert await runtime.execute('print(page[-3:])') == (True, "end\n")


async def test_recoverable_errors_and_permissions():
    async with MontyRuntime.open() as runtime:
        calls = [call(code, str(i)) for i, code in enumerate([
            'def !', 'open("example.txt").read()', 'import socket',
            'len("a" * 80000000)', 'print(42)',
        ])]
        batch = await Executor([CodeToolProvider(runtime)]).execute_batch(calls)
        assert batch.error is None
        assert [r.ok for r in batch.results] == [False] * 4 + [True]
        assert "MemoryError" in batch.results[3].content
        assert batch.results[-1].content == "42\n"


async def test_session_loss_stops_run(tmp_path):
    session = AsyncMock()
    session.feed_run.side_effect = ConnectionError("worker lost")
    provider = CodeToolProvider(MontyRuntime(session, {}))
    llm = FakeLLM([LLMResponse(tool_calls=[call("1"), call("2", "2")])])
    summary = await Agent(Executor([provider]), llm, runs_dir=tmp_path).run("task")
    assert summary.status == "failed" and "worker lost" in summary.error
    session.feed_run.assert_awaited_once()
