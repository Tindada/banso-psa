"""One persistent Monty session per run, with fresh output for each execution."""

import asyncio
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager

from pydantic_monty import AsyncMonty, AsyncMontySession, MontyRuntimeError, MontySyntaxError

MAX_OUTPUT = 15_000
TRUNCATED = "\n[Output truncated. Print a smaller slice.]"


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
            async with asyncio.timeout(60):
                await self.session.feed_run(
                    code,
                    external_lookup=self.functions,
                    print_callback=output.capture,
                )
        except (MontySyntaxError, MontyRuntimeError) as exc:
            error = str(exc)[:2000]
            output.content = "\n".join(filter(None, [output.content, error]))
            return False, output
        except TimeoutError as exc:
            # Cancelling a feed can invalidate the session.
            raise RuntimeError("Monty execution exceeded 60 seconds") from exc
        return True, output
