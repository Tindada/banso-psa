import asyncio

import pytest

from banso_psa.core.plugins.code.sdk_calls import wrap_sdk_functions


async def test_concurrent_calls_recorded_in_start_order_with_bound_arguments():
    records = []
    ready = asyncio.Event()

    async def lookup(query, count=10):
        if query == "first":
            await ready.wait()
        else:
            ready.set()
        return []

    call = wrap_sdk_functions({"find": lookup}, records, timeout=2)["find"]
    await asyncio.gather(call("first"), call(count=5, query="second"))
    assert [r["args"] for r in records] == [
        {"query": "first", "count": 10},
        {"query": "second", "count": 5},
    ]
    for record in records:
        assert record["name"] == "find" and record["ok"]
        assert record["duration_ms"] >= 0 and "error" not in record
        assert record["result_type"] == "list" and record["result_length"] == 0


async def test_sync_call_summarizes_bytes_and_preserves_results():
    records = []
    result = {"a": 1, "b": 2}

    def parse(content):
        return result if content else None

    call = wrap_sdk_functions({"parse": parse}, records, timeout=0)["parse"]
    assert call(b"abc") is result
    assert records[0]["args"] == {"content": {"bytes": 3}}
    assert records[0]["result_type"] == "dict" and records[0]["result_length"] == 2
    assert call(b"") is None
    assert records[1]["result_type"] == "NoneType" and "result_length" not in records[1]
    with pytest.raises(TypeError):
        call()
    assert records[2]["args"] == {} and records[2]["error"] == "TypeError"


async def test_sdk_timeout_and_cancellation_propagate():
    records = []
    started = asyncio.Event()

    async def request(wait=False):
        if wait:
            started.set()
            await asyncio.sleep(10)
        raise TimeoutError("request timed out")

    call = wrap_sdk_functions({"request": request}, records, timeout=2)["request"]
    with pytest.raises(TimeoutError, match="request timed out"):
        await call()
    task = asyncio.create_task(call(True))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [r["error"] for r in records] == ["TimeoutError", "CancelledError"]
    for record in records:
        assert not record["ok"]
        assert "result_type" not in record and "result_length" not in record
