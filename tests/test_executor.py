from __future__ import annotations

import asyncio

import pytest

from browser_agent.browser.mcp_backend import PlaywrightMCPBackend
from browser_agent.core.executor import execute_batch, get_tools
from browser_agent.models import ToolCall, ToolResult

from .fakes import FakeBrowser


def test_model_tools_append_done_to_browser_schemas() -> None:
    browser = PlaywrightMCPBackend()
    tools = get_tools(browser)
    assert browser.tools() == tools[:-1]
    params = tools[-1]["function"]["parameters"]
    assert list(params["properties"]) == params["required"] == ["answer"]
    names = [t["function"]["name"] for t in tools]
    assert names == [
        "goto",
        "click",
        "type",
        "press_key",
        "scroll",
        "go_back",
        "switch_tab",
        "done",
    ]
    for tool in tools:
        assert tool["type"] == "function"
        assert "parameters" in tool["function"]


def test_duplicate_tool_names(monkeypatch: pytest.MonkeyPatch) -> None:
    browser = FakeBrowser([], {})
    tools = get_tools(browser)
    for duplicate in (tools[0], tools[-1]):
        monkeypatch.setattr(browser, "tools", lambda: [*tools[:-1], duplicate])
        with pytest.raises(ValueError, match="Duplicate"):
            get_tools(browser)


async def test_empty_batch_continues() -> None:
    batch = await execute_batch(FakeBrowser([], {}), [], current_url="")
    assert (batch.status, batch.results, batch.error) == ("continue", [], None)


@pytest.mark.parametrize("name", ["click", "new_tool"])
async def test_same_url_action_skips_done(name: str) -> None:
    browser = FakeBrowser([], {
        "a": ToolResult(tool_call_id="a", name=name, ok=True, content="OK", url_after="same"),
    })
    calls = [ToolCall(id="a", name=name), ToolCall(id="b", name="done", arguments={"answer": "x"})]
    batch = await execute_batch(browser, calls, current_url="same")
    assert batch.status == "continue" and batch.error is None
    assert [r.tool_call_id for r in batch.results] == ["a", "b"]
    assert batch.results[1].skipped and not batch.results[1].ok


def form_calls() -> list[ToolCall]:
    return [
        ToolCall(id="a", name="type", arguments={"ref": "e1", "text": "hello"}),
        ToolCall(id="b", name="type", arguments={"ref": "e2", "text": "world"}),
    ]


@pytest.mark.parametrize(
    "submit,ok,url,skip",
    [
        (False, True, "same", False),
        ("false", True, "same", False),
        (True, True, "same", True),
        (False, False, "same", True),
        (False, True, "changed", True),
    ],
)
async def test_form_batch(submit: bool | str, ok: bool, url: str, skip: bool) -> None:
    calls = form_calls()
    calls[0].arguments["submit"] = submit
    browser = FakeBrowser([], {
        "a": ToolResult(tool_call_id="a", name="type", ok=ok, content="first", url_after=url),
        "b": ToolResult(tool_call_id="b", name="type", ok=True, content="second"),
    })
    batch = await execute_batch(browser, calls, current_url="same")
    assert batch.status == "continue"
    assert browser.executed == (["a"] if skip else ["a", "b"])
    assert batch.results[1].skipped is skip


@pytest.mark.parametrize("args,answer", [
    ({"answer": "blocked"}, "blocked"),
    ({"answer": ""}, ""),
    ({}, None),
    ({"answer": "blocked", "success": False}, None),
])
async def test_done_stops_batch(args: dict, answer: str | None) -> None:
    valid = answer is not None
    browser = FakeBrowser([], {})
    calls = [ToolCall(id="d", name="done", arguments=args), *form_calls()]
    batch = await execute_batch(browser, calls, current_url="")
    assert batch.status == ("done" if valid else "continue")
    assert batch.answer == answer
    assert [r.skipped for r in batch.results] == [False, True, True]
    assert batch.results[0].ok is valid
    assert browser.executed == []


async def test_fatal_error_returns_original_exception_and_partial_results() -> None:
    first = ToolResult(tool_call_id="a", name="type", ok=True, content="saved")
    error = BrokenPipeError("MCP disconnected")
    browser = FakeBrowser([], {"a": first, "b": error})
    batch = await execute_batch(browser, form_calls(), current_url="")
    assert batch.status == "error" and batch.error is error
    assert batch.results == [first] and error.__traceback__ is not None


async def test_executor_propagates_cancellation() -> None:
    browser = FakeBrowser([], {"a": asyncio.CancelledError()})
    with pytest.raises(asyncio.CancelledError):
        await execute_batch(browser, form_calls(), current_url="")
    assert browser.executed == ["a"]
