"""One persistent Monty session per run, with fresh output for each execution."""

import asyncio
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from inspect import iscoroutinefunction

from pydantic_monty import AsyncMonty, AsyncMontySession, MontyRuntimeError, MontySyntaxError, OSAccess

MAX_OUTPUT = 15_000
MAX_FILE_BYTES = 50_000_000
SDK_TIMEOUT = 60
EXEC_TIMEOUT = 180
TRUNCATED = "\n[Output truncated. Print a smaller slice.]"


def _timed_functions(functions: Mapping[str, Callable]) -> dict[str, Callable]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + SDK_TIMEOUT

    def wrap(func: Callable) -> Callable:
        if not iscoroutinefunction(func):
            return func

        async def wrapped(*args, **kwargs):
            if loop.time() >= deadline:
                raise TimeoutError("SDK time budget exhausted")
            timeout = asyncio.timeout_at(deadline)
            try:
                async with timeout:
                    return await func(*args, **kwargs)
            except TimeoutError:
                if timeout.expired():
                    raise TimeoutError("SDK time budget exhausted") from None
                raise

        return wrapped

    return {name: wrap(func) for name, func in functions.items()}


class Output:
    def __init__(self):
        self.content = ""
        self.total_chars = 0
        self.truncated = False

    def capture(self, stream: str, data: str) -> None:
        if stream != "stdout":
            return
        self.total_chars += len(data)
        if self.truncated:
            return
        remaining = MAX_OUTPUT - len(self.content)
        self.content += data[:remaining]
        if len(data) > remaining:
            self.truncated = True
            self.content += TRUNCATED


class MontyRuntime:
    def __init__(self, session: AsyncMontySession, functions: Mapping[str, Callable]):
        self.session = session
        self.functions = functions
        self.fs = OSAccess(max_total_file_bytes=MAX_FILE_BYTES)

    @classmethod
    @asynccontextmanager
    async def open(
        cls, functions: Mapping[str, Callable] | None = None
    ) -> AsyncGenerator["MontyRuntime", None]:
        limits = {
            "max_feed_duration_secs": 5.0,
            "max_memory": 64_000_000,
            "max_recursion_depth": 100,
            "max_suspensions": 1000,
        }
        async with AsyncMonty() as pool:
            async with pool.checkout(limits=limits) as session:
                yield cls(session, functions or {})

    async def execute(self, code: str) -> tuple[bool, Output]:
        output = Output()
        try:
            async with asyncio.timeout(EXEC_TIMEOUT):
                await self.session.feed_run(
                    code,
                    external_lookup=_timed_functions(self.functions),
                    print_callback=output.capture,
                    os=self.fs,
                )
        except (MontySyntaxError, MontyRuntimeError) as exc:
            error = str(exc)[:2000]
            output.content = "\n".join(filter(None, [output.content, error]))
            return False, output
        except TimeoutError as exc:
            # Cancelling a feed can invalidate the session.
            raise RuntimeError(f"Monty execution exceeded {EXEC_TIMEOUT} seconds") from exc
        return True, output
