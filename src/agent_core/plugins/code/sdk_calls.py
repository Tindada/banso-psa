"""Per-execution SDK call records and a shared deadline for async functions."""

import asyncio
import inspect
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from typing import Any, NotRequired, TypedDict


class ByteSummary(TypedDict):
    bytes: int


type ArgValue = str | int | float | bool | None | ByteSummary


class SDKCall(TypedDict):
    name: str
    args: dict[str, ArgValue]
    duration_ms: int
    ok: bool
    error: NotRequired[str]
    result_type: NotRequired[str]
    result_length: NotRequired[int]


def _argument(value: Any) -> ArgValue:
    if isinstance(value, bytes):
        return {"bytes": len(value)}
    if value is None or type(value) in (str, int, float, bool):
        return value
    return type(value).__name__


def _arguments(signature: inspect.Signature | None, args: tuple, kwargs: dict) -> dict[str, ArgValue]:
    if signature is None:
        return {}
    try:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return {key: _argument(value) for key, value in bound.arguments.items()}
    except Exception:
        # Invalid arguments must not mask the actual call.
        return {}


def _success(record: SDKCall, result: Any) -> None:
    record["ok"] = True
    record["result_type"] = type(result).__name__
    if type(result) in (str, bytes, list, tuple, dict):
        record["result_length"] = len(result)


def wrap_sdk_functions(
    functions: Mapping[str, Callable], records: list[SDKCall], timeout: float
) -> dict[str, Callable]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout

    def wrap(name: str, func: Callable) -> Callable:
        try:
            signature = inspect.signature(func)
        except Exception:
            signature = None

        @contextmanager
        def track(args: tuple, kwargs: dict) -> Generator[SDKCall, None, None]:
            start = loop.time()
            record = SDKCall(name=name, args=_arguments(signature, args, kwargs), ok=False, duration_ms=0)
            records.append(record)
            try:
                yield record
            except (Exception, asyncio.CancelledError) as exc:
                record["error"] = type(exc).__name__
                raise
            finally:
                record["duration_ms"] = round((loop.time() - start) * 1000)

        def sync_call(*args, **kwargs):
            with track(args, kwargs) as record:
                result = func(*args, **kwargs)
                _success(record, result)
                return result

        async def async_call(*args, **kwargs):
            with track(args, kwargs) as record:
                if loop.time() >= deadline:
                    raise TimeoutError("SDK time budget exhausted")
                budget = asyncio.timeout_at(deadline)
                try:
                    async with budget:
                        result = await func(*args, **kwargs)
                except TimeoutError:
                    if budget.expired():
                        raise TimeoutError("SDK time budget exhausted") from None
                    raise
                _success(record, result)
                return result

        return async_call if inspect.iscoroutinefunction(func) else sync_call

    return {name: wrap(name, func) for name, func in functions.items()}
