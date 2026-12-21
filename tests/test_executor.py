import asyncio

import pytest

from agent_core import Executor
from agent_core.models import ToolCall, ToolResult
from .fakes import FakeProvider


def test_duplicate_names():
    with pytest.raises(ValueError, match="echo"):
        Executor([FakeProvider(), FakeProvider()])


def test_no_providers():
    assert Executor([]).tools() == []


async def test_routing_and_order():
    a, b = FakeProvider(), FakeProvider(name="other")
    executor = Executor([a, b])
    assert [s["function"]["name"] for s in executor.tools()] == ["echo", "other"]
    empty = await executor.execute_batch([])
    assert empty.results == [] and empty.error is None
    calls = [ToolCall(id=str(i), name=n) for i, n in enumerate(["echo", "other", "echo"])]
    batch = await executor.execute_batch(calls)
    assert a.executed == ["0", "2"] and b.executed == ["1"]
    assert [r.tool_call_id for r in batch.results] == ["0", "1", "2"]


async def test_failures_do_not_stop_batch():
    provider = FakeProvider({"a": ToolResult(tool_call_id="a", name="echo", ok=False, content="error")})
    calls = [
        ToolCall(id="1", name="unknown"),
        ToolCall(id="2", name="echo", parse_error="bad json"),
        ToolCall(id="a", name="echo"),
        ToolCall(id="b", name="echo"),
    ]
    batch = await Executor([provider]).execute_batch(calls)
    assert batch.error is None
    assert provider.executed == ["a", "b"]
    assert [r.tool_call_id for r in batch.results] == [c.id for c in calls]
    assert all(not r.ok and r.content for r in batch.results[:3])
    assert batch.results[-1].ok


async def test_cancel_propagates():
    provider = FakeProvider({"a": asyncio.CancelledError()})
    with pytest.raises(asyncio.CancelledError):
        await Executor([provider]).execute_batch([ToolCall(id="a", name="echo")])


async def test_mismatched_result_is_fatal():
    provider = FakeProvider({"a": ToolResult(tool_call_id="other", name="echo", ok=True, content="OK")})
    batch = await Executor([provider]).execute_batch([ToolCall(id="a", name="echo")])
    assert isinstance(batch.error, ValueError) and "Mismatched" in str(batch.error)
