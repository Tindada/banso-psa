import asyncio
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("pydantic_monty")

from banso_psa.core import Agent, TraceSession
from banso_psa.core.trace import read_events
from banso_psa.core.executor import Executor
from banso_psa.core.models import LLMResponse, ToolCall
from banso_psa.core.plugins.code import runtime as code_runtime
from banso_psa.core.plugins.code.provider import CodeToolProvider
from banso_psa.core.plugins.code.runtime import MAX_OUTPUT, MontyRuntime

from .fakes import FakeLLM


def call(code, id="1"):
    return ToolCall(id=id, name="exec", arguments={"code": code})


async def test_agent_reuses_pages_but_replays_only_stdout(tmp_path):
    started = []
    ready = asyncio.Event()

    async def fetch(url):
        started.append(url)
        if len(started) == 2:
            ready.set()
        await asyncio.wait_for(ready.wait(), timeout=2)
        return f"private-{url}"

    llm = FakeLLM([
        LLMResponse(tool_calls=[call(
            'import asyncio\npages = await asyncio.gather(fetch("a"), fetch("b"))\n'
            'print(len(pages))\npages'
        )]),
        LLMResponse(tool_calls=[call('print("source", pages[1][-1], sep="=", end="")', "2")]),
        LLMResponse(content="done"),
    ])
    async with MontyRuntime.open({"fetch": fetch}) as runtime:
        executor = Executor([CodeToolProvider(runtime)])
        assert [t["function"]["name"] for t in executor.tools()] == ["exec"]
        session = TraceSession.create(tmp_path)
        summary = await Agent(executor, llm).run("task", session)
    assert summary.status == "completed"
    messages = [m for m in llm.seen_messages[-1] if m["role"] == "tool"]
    assert [m["content"] for m in messages] == ["2\n", "source=b"]
    assert all("meta" not in m for m in messages)
    trace = read_events(session.path)[2:]
    calls = trace[0].tool_results[0].meta["sdk_calls"]
    assert [c["args"]["url"] for c in calls] == started
    assert all(c["name"] == "fetch" for c in calls)
    assert "sdk_calls" not in trace[1].tool_results[0].meta
    async with MontyRuntime.open() as other:
        ok, output = await other.execute("print(pages)")
        assert not ok and "NameError" in output.content
        assert output.output_chars == 0


async def test_output_budget_per_exec():
    async with MontyRuntime.open() as runtime:
        provider = CodeToolProvider(runtime)
        exact = await provider.execute(call(f'page = "字" * {MAX_OUTPUT} + "end"\nprint(page[:-3], end="")'))
        assert exact.ok and exact.content == "字" * MAX_OUTPUT
        assert exact.meta == {"output_chars": MAX_OUTPUT, "truncated": False}

        result = await provider.execute(call('print("ab")\nprint(page)\nprint("again")'))
        assert result.ok and result.content[:MAX_OUTPUT] == "ab\n" + "字" * (MAX_OUTPUT - 3)
        assert result.content[MAX_OUTPUT:].count("truncated") == 1 and "again" not in result.content
        assert result.meta == {"output_chars": MAX_OUTPUT + len("ab\nend\nagain\n"), "truncated": True}

        tail = await provider.execute(call('print(page[-3:])'))
        assert tail.ok and tail.content == "end\n"
        assert tail.meta == {"output_chars": 4, "truncated": False}


async def test_files_persist_only_within_a_session():
    async with MontyRuntime.open() as runtime:
        ok, output = await runtime.execute(
            'from pathlib import Path\nPath("page.md").write_text("saved")'
        )
        assert ok and output.content == ""
        ok, output = await runtime.execute('print(open("/page.md").read())')
        assert ok and output.content == "saved\n"

    async with MontyRuntime.open() as other:
        ok, output = await other.execute('from pathlib import Path\nprint(Path("/page.md").exists())')
        assert ok and output.content == "False\n"


async def test_file_quota_is_shared_and_recoverable(monkeypatch):
    monkeypatch.setattr(code_runtime, "MAX_FILE_BYTES", 5)
    async with MontyRuntime.open() as runtime:
        ok, _ = await runtime.execute('from pathlib import Path\nPath("a").write_text("1234")')
        assert ok
        ok, output = await runtime.execute('Path("b").write_text("56")')
        assert not ok and "OSError" in output.content
        ok, output = await runtime.execute('print(Path("a").read_text())')
        assert ok and output.content == "1234\n"


async def test_host_files_and_environment_are_private(tmp_path, monkeypatch):
    host_file = tmp_path / "host.txt"
    host_file.write_text("private")
    monkeypatch.setenv("MONTY_HOST_ONLY", "private")
    async with MontyRuntime.open() as runtime:
        ok, output = await runtime.execute(f'open({str(host_file)!r}).read()')
        assert not ok and "FileNotFoundError" in output.content
        ok, output = await runtime.execute('import os\nprint(os.getenv("MONTY_HOST_ONLY"))')
        assert ok and output.content == "None\n"


async def test_recoverable_errors_and_permissions():
    async with MontyRuntime.open() as runtime:
        calls = [call(code, str(i)) for i, code in enumerate([
            'def !', 'import socket',
            'len("a" * 80000000)', 'print(42)',
        ])]
        executor = Executor([CodeToolProvider(runtime)])
        results = [r async for r in executor.execute_batch(calls)]
        assert [r.ok for r in results] == [False] * 3 + [True]
        assert "MemoryError" in results[2].content
        assert results[-1].content == "42\n"


async def test_sdk_deadline_shared_across_functions_and_reset_per_exec(monkeypatch):
    monkeypatch.setattr(code_runtime, "SDK_TIMEOUT", 0.3)

    async def search():
        await asyncio.sleep(0.18)
        return "saved"

    async def fetch():
        await asyncio.sleep(0.18)
        return "new"

    async with MontyRuntime.open({"search": search, "fetch": fetch}) as runtime:
        ok, output = await runtime.execute("hit = await search()\nprint(await fetch())")
        assert not ok and "TimeoutError: SDK time budget exhausted" in output.content
        first, second = output.sdk_calls
        assert first["ok"] and first["name"] == "search"
        assert not second["ok"] and second["error"] == "TimeoutError"
        ok, output = await runtime.execute("print(hit, await fetch())")
        assert ok and output.content == "saved new\n"


async def test_expired_budget_prevents_retries(monkeypatch):
    monkeypatch.setattr(code_runtime, "SDK_TIMEOUT", 0.1)
    calls = []

    async def fetch():
        calls.append(1)
        await asyncio.sleep(5)

    async with MontyRuntime.open({"fetch": fetch}) as runtime:
        ok, output = await runtime.execute(
            "for i in range(4):\n"
            "    try:\n"
            "        await fetch()\n"
            "    except TimeoutError:\n"
            "        print(i)"
        )
        assert ok and output.content == "0\n1\n2\n3\n"
        assert len(calls) == 1
        assert [c["error"] for c in output.sdk_calls] == ["TimeoutError"] * 4


async def test_hard_timeout_stops_batch(monkeypatch):
    monkeypatch.setattr(code_runtime, "EXEC_TIMEOUT", 0.1)

    async def slow():
        await asyncio.sleep(5)

    async with MontyRuntime.open({"slow": slow}) as runtime:
        executor = Executor([CodeToolProvider(runtime)])
        calls = [call("await slow()"), call("print(1)", "2")]
        with pytest.raises(RuntimeError, match="Monty execution exceeded"):
            await anext(executor.execute_batch(calls))
        with pytest.raises(RuntimeError, match="invalidated"):
            await runtime.execute("print(1)")


async def test_session_loss_stops_run(tmp_path):
    session = AsyncMock()
    session.feed_run.side_effect = ConnectionError("worker lost")
    provider = CodeToolProvider(MontyRuntime(session, {}))
    llm = FakeLLM([LLMResponse(tool_calls=[call("1"), call("2", "2")])])
    summary = await Agent(Executor([provider]), llm).run("task", TraceSession.create(tmp_path))
    assert summary.status == "failed" and "worker lost" in summary.error
    session.feed_run.assert_awaited_once()


async def test_html_and_url_helpers_across_executions():
    async with MontyRuntime.open() as runtime:
        ok, output = await runtime.execute("""
import html
import urllib.parse
from urllib.parse import urljoin, urlparse, urlsplit, parse_qs, parse_qsl
assert html.escape('<a href="x">') == '&lt;a href=&quot;x&quot;&gt;'
assert urllib.parse.quote('a b/c') == 'a%20b/c'
assert urllib.parse.unquote('%E4%B8%AD') == '中'
assert urllib.parse.quote_plus('a +') == 'a+%2B'
assert urllib.parse.unquote_plus('a+%2B') == 'a +'
query = urllib.parse.urlencode({'tag': ['a b', 'c']}, doseq=True)
url = urljoin('https://example.org/a/', '../b?' + query)
""")
        assert ok, output.content
        ok, output = await runtime.execute("""
assert html.unescape('a&amp;b') == 'a&b'
assert urlparse(url).netloc == 'example.org'
parts = urlsplit(url)
assert parts.path == '/b'
assert parse_qs(parts.query) == {'tag': ['a b', 'c']}
assert parse_qsl(parts.query) == [('tag', 'a b'), ('tag', 'c')]
print(url)
""")
        assert ok, output.content
        assert output.content == "https://example.org/b?tag=a+b&tag=c\n"
        assert "sdk_calls" not in output.meta


async def test_urllib_request_is_not_exposed():
    async with MontyRuntime.open() as runtime:
        ok, output = await runtime.execute("import urllib.request")
        assert not ok and "ModuleNotFoundError" in output.content


async def test_external_calls_share_session_suspension_limit():
    async with MontyRuntime.open() as runtime:
        ok, output = await runtime.execute('import html\nfor _ in range(5000): html.unescape("&amp;")')
        assert ok, output.content
        ok, output = await runtime.execute('for _ in range(5001): html.escape("<")')
        assert not ok and "suspension limit 10000 exceeded" in output.content
