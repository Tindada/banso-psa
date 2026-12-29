"""One persistent Monty session per conversation, with fresh output for each execution."""

import asyncio
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager

from pydantic_monty import AsyncMonty, AsyncMontySession, MontyRuntimeError, MontySyntaxError, OSAccess

from .external_modules import EXTERNAL_MODULES
from .sdk_calls import SDKCall, wrap_sdk_functions

MAX_OUTPUT = 15_000
MAX_FILE_BYTES = 50_000_000
SDK_TIMEOUT = 60
EXEC_TIMEOUT = 180
TRUNCATED = "\n[Output truncated. Print a smaller slice.]"


class Output:
    def __init__(self):
        self.content = ""
        self.output_chars = 0
        self.truncated = False
        self.sdk_calls: list[SDKCall] = []

    @property
    def meta(self) -> dict[str, object]:
        meta: dict[str, object] = {"output_chars": self.output_chars, "truncated": self.truncated}
        if self.sdk_calls:
            meta["sdk_calls"] = self.sdk_calls
        return meta

    def capture(self, stream: str, data: str) -> None:
        if stream != "stdout":
            return
        self.output_chars += len(data)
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
        self._invalid = False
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
            "max_suspensions": 10_000,
        }
        async with AsyncMonty() as pool:
            async with pool.checkout(limits=limits, external_modules=EXTERNAL_MODULES) as session:
                yield cls(session, functions or {})

    async def execute(self, code: str) -> tuple[bool, Output]:
        if self._invalid:
            raise RuntimeError("Monty session invalidated. Open a new session.")
        output = Output()
        try:
            async with asyncio.timeout(EXEC_TIMEOUT):
                await self.session.feed_run(
                    code,
                    external_lookup=wrap_sdk_functions(self.functions, output.sdk_calls, SDK_TIMEOUT),
                    print_callback=output.capture,
                    os=self.fs,
                )
        except (MontySyntaxError, MontyRuntimeError) as exc:
            error = str(exc)[:2000]
            output.content = "\n".join(filter(None, [output.content, error]))
            return False, output
        except asyncio.CancelledError:
            self._invalid = True
            raise
        except TimeoutError as exc:
            self._invalid = True
            raise RuntimeError(f"Monty execution exceeded {EXEC_TIMEOUT} seconds") from exc
        return True, output
