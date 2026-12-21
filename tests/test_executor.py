import asyncio

import pytest

from agent_core import Executor
from agent_core.models import ToolCall, ToolResult
from .fakes import FakeProvider


@pytest.mark.parametrize("name", ["done", "echo"])
def test_duplicate_names(name):
    with pytest.raises(ValueError, match=name):
        Executor([FakeProvider(), FakeProvider(name=name)])


async def test_routing_and_order():
    a, b = FakeProvider(), FakeProvider(name="other")
    executor = Executor([a, b])
    assert [s["function"]["name"] for s in executor.tools()] == ["echo", "other", "done"]
    assert (await executor.execute_batch([])).status == "continue"
    calls = [ToolCall(id=str(i), name=n) for i, n in enumerate(["echo", "other", "echo"])]
    batch = await executor.execute_batch(calls)
    assert a.executed == ["0", "2"] and b.executed == ["1"]
    assert [r.tool_call_id for r in batch.results] == ["0", "1", "2"]


async def test_only_valid_done_stops_batch():
    provider = FakeProvider({"a": ToolResult(tool_call_id="a", name="echo", ok=False, content="error")})
    calls = [
        ToolCall(id="1", name="unknown"),
        ToolCall(id="2", name="echo", parse_error="bad json"),
        ToolCall(id="3", name="done"),
        ToolCall(id="a", name="echo"),
        ToolCall(id="4", name="done", arguments={"answer": "finished"}),
        ToolCall(id="5", name="echo"),
    ]
    batch = await Executor([provider]).execute_batch(calls)
    assert batch.status == "done" and batch.answer == "finished"
    assert provider.executed == ["a"]
    assert [r.tool_call_id for r in batch.results] == [c.id for c in calls]
    assert all(not r.ok and r.content and not r.skipped for r in batch.results[:4])
    assert batch.results[4].ok and batch.results[5].skipped


async def test_cancel_propagates():
    provider = FakeProvider({"a": asyncio.CancelledError()})
    with pytest.raises(asyncio.CancelledError):
        await Executor([provider]).execute_batch([ToolCall(id="a", name="echo")])


@pytest.mark.parametrize("args,answer", [
    ({"answer": "blocked"}, "blocked"),
    ({"answer": ""}, ""),
    ({}, None),
    ({"answer": "blocked", "success": False}, None),
])
async def test_done_validation(args, answer):
    provider = FakeProvider()
    batch = await Executor([provider]).execute_batch([
        ToolCall(id="d", name="done", arguments=args),
        ToolCall(id="e", name="echo"),
    ])
    valid = answer is not None
    assert batch.status == ("done" if valid else "continue")
    assert batch.answer == answer
    assert batch.results[1].skipped is valid
    assert provider.executed == ([] if valid else ["e"])


async def test_mismatched_result_is_fatal():
    provider = FakeProvider({"a": ToolResult(tool_call_id="other", name="echo", ok=True, content="OK")})
    batch = await Executor([provider]).execute_batch([ToolCall(id="a", name="echo")])
    assert batch.status == "error" and "Mismatched" in str(batch.error)
