import asyncio
import multiprocessing
import os
import time

import pytest

from banso_psa.core.plugins.code.process import run_isolated


async def test_process_result_and_errors():
    assert await run_isolated(os.getpid, timeout=5) != os.getpid()
    with pytest.raises(ValueError, match="invalid literal"):
        await run_isolated(int, "bad", timeout=5)
    with pytest.raises(ValueError, match="exceeds"):
        await run_isolated(str, "字", timeout=5, max_result_bytes=4)


async def test_timeout_and_cancellation_reap_process():
    before = {p.pid for p in multiprocessing.active_children()}
    with pytest.raises(TimeoutError):
        await run_isolated(time.sleep, 30, timeout=0.1)
    assert {p.pid for p in multiprocessing.active_children()} <= before

    task = asyncio.create_task(run_isolated(time.sleep, 30, timeout=10))
    await asyncio.sleep(0)
    assert {p.pid for p in multiprocessing.active_children()} - before
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert {p.pid for p in multiprocessing.active_children()} <= before
