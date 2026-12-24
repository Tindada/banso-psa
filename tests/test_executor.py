import asyncio

import pytest

from banso_psa.core import Executor
from banso_psa.core.models import ToolCall, ToolResult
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
    assert [r async for r in executor.execute_batch([])] == []
    calls = [ToolCall(id=str(i), name=n) for i, n in enumerate(["echo", "other", "echo"])]
    results = [r async for r in executor.execute_batch(calls)]
    assert a.executed == ["0", "2"] and b.executed == ["1"]
    assert [r.tool_call_id for r in results] == ["0", "1", "2"]


async def test_failures_do_not_stop_batch():
    provider = FakeProvider({"a": ToolResult(tool_call_id="a", name="echo", ok=False, content="error")})
    calls = [
        ToolCall(id="1", name="unknown"),
        ToolCall(id="2", name="echo", parse_error="bad json"),
        ToolCall(id="a", name="echo"),
        ToolCall(id="b", name="echo"),
    ]
    results = [r async for r in Executor([provider]).execute_batch(calls)]
    assert provider.executed == ["a", "b"]
    assert [r.tool_call_id for r in results] == [c.id for c in calls]
    assert all(not r.ok and r.content for r in results[:3])
    assert results[-1].ok


async def test_cancel_propagates():
    provider = FakeProvider({"a": asyncio.CancelledError()})
    with pytest.raises(asyncio.CancelledError):
        await anext(Executor([provider]).execute_batch([ToolCall(id="a", name="echo")]))


async def test_mismatched_result_is_fatal():
    provider = FakeProvider({"a": ToolResult(tool_call_id="other", name="echo", ok=True, content="OK")})
    with pytest.raises(ValueError, match="Mismatched"):
        await anext(Executor([provider]).execute_batch([ToolCall(id="a", name="echo")]))


async def test_yields_before_executing_next_call_and_stops_on_error():
    provider = FakeProvider({"b": BrokenPipeError("disconnected")})
    calls = [ToolCall(id=i, name="echo") for i in ("a", "b", "c")]
    stream = Executor([provider]).execute_batch(calls)
    assert (await anext(stream)).tool_call_id == "a"
    assert provider.executed == ["a"]
    with pytest.raises(BrokenPipeError, match="disconnected"):
        await anext(stream)
    assert provider.executed == ["a", "b"]
