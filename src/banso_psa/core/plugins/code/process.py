"""Run trusted, importable functions in disposable processes. No OS sandbox."""

import asyncio
import json
import logging
import multiprocessing
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any

_ERRORS = {cls.__name__: cls for cls in (ValueError, TypeError, TimeoutError, RuntimeError)}


def _worker(pipe: Connection, func: Callable, limit: int | None) -> None:
    # Silence parser diagnostics only in this worker. Exceptions still travel over the pipe.
    logging.basicConfig(handlers=[logging.NullHandler()], force=True)
    logging.captureWarnings(True)
    with pipe:
        try:
            result = func(*pipe.recv())
            data = bytearray()
            encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            for chunk in encoder.iterencode(result):
                data.extend(chunk.encode())
                if limit is not None and len(data) > limit:
                    raise ValueError(f"Result exceeds {limit} bytes")
        except Exception as exc:
            pipe.send_bytes(json.dumps([type(exc).__name__, str(exc)]).encode())
        else:
            pipe.send_bytes(b"")
            pipe.send_bytes(data)


def _exchange(pipe: Connection, args: tuple) -> Any:
    # Keep large inputs out of synchronous process startup. Only accept JSON back.
    try:
        pipe.send(args)
        error = pipe.recv_bytes()
        if not error:
            return json.loads(pipe.recv_bytes())
    except (EOFError, OSError) as exc:
        raise RuntimeError("Worker exited without a complete result") from exc
    name, message = json.loads(error)
    raise _ERRORS.get(name, RuntimeError)(message)


async def run_isolated(
    func: Callable, *args, timeout: float, max_result_bytes: int | None = None
) -> Any:
    """Return a JSON-compatible result. Kill and reap the worker on cancellation."""
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    with parent, child:
        process = ctx.Process(target=_worker, args=(child, func, max_result_bytes))
        process.start()
        child.close()
        exchange = asyncio.create_task(asyncio.to_thread(_exchange, parent, args))
        try:
            async with asyncio.timeout(timeout):
                return await asyncio.shield(exchange)
        finally:
            if process.is_alive():
                process.kill()
            await asyncio.to_thread(process.join)
            process.close()
            await asyncio.gather(exchange, return_exceptions=True)
