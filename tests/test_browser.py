from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

pytest.importorskip("mcp")

from mcp import types as mcp_types
from mcp.shared.exceptions import MCPError

from agent_core import Agent, Executor
from agent_core.models import LLMResponse, RunSummary, StepRecord, ToolCall
from agent_core.cli import browser as cli
from agent_core.plugins.browser.mcp_backend import PlaywrightMCPBackend
from agent_core.plugins.browser.tools import validate_tool_call

from .fakes import FakeLLM


def test_browser_tool_validation() -> None:
    valid = validate_tool_call(ToolCall(id="1", name="click", arguments={"ref": "e5"}))
    assert valid.ref == "e5"  # type: ignore[attr-defined]

    # Missing required field
    with pytest.raises(ValidationError):
        validate_tool_call(ToolCall(id="2", name="click", arguments={}))

    # URL scheme guard on goto
    assert validate_tool_call(
        ToolCall(id="4", name="goto", arguments={"url": "https://example.com"})
    )
    with pytest.raises(ValidationError):
        validate_tool_call(
            ToolCall(id="5", name="goto", arguments={"url": "file:///etc/passwd"})
        )

    with pytest.raises(ValueError, match="Unknown tool"):
        validate_tool_call(ToolCall(id="6", name="nonexistent", arguments={}))


async def test_browser_rejects_unknown_tool() -> None:
    browser = PlaywrightMCPBackend()
    result = await browser.execute(ToolCall(id="d", name="unknown"))
    assert not result.ok and "Unknown tool" in result.content


def test_inline_snapshot_handles_embedded_fences_and_truncation():
    backend = PlaywrightMCPBackend()
    raw = (
        "### Page state\n"
        "- Page URL: https://github.com/example/repo\n"
        "- Page Title: Example Repo\n"
        "- Page Snapshot:\n"
        "```yaml\n"
        '- code "```python\\nprint(1)\\n```" [ref=e1]\n'
        '- link "Issues" [ref=e2]\n'
        "```\n"
    )
    obs_full = backend._parse_observation(raw, max_chars=5000)
    assert obs_full.url == "https://github.com/example/repo"
    assert obs_full.title == "Example Repo"
    assert '[ref=e2]' in obs_full.snapshot
    assert "Snapshot truncated" not in obs_full.snapshot

    obs_trunc = backend._parse_observation(raw, max_chars=20)
    assert obs_trunc.snapshot.startswith(obs_full.snapshot[:20])
    assert "Snapshot truncated" in obs_trunc.snapshot


@pytest.fixture
def snapshot_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".playwright-mcp" / "page.yml"
    path.parent.mkdir()
    path.write_text('- link "Top Story" [ref=f1e40]\n', encoding="utf-8")
    return path


def test_observation_reads_snapshot_file_and_tabs(snapshot_file):
    backend = PlaywrightMCPBackend()
    raw_ref = (
        "### Open tabs\n"
        "- 0: [](about:blank)\n"
        "- 1: (current) [Hacker News](https://news.ycombinator.com/)\n"
        "### Page\n"
        "- Page URL: https://news.ycombinator.com/\n"
        "- Page Title: Hacker News\n"
        "### Snapshot r1\n"
        f"- [Snapshot]({snapshot_file})\n"
    )
    obs_file = backend._parse_observation(raw_ref, max_chars=5000)
    assert obs_file.url == "https://news.ycombinator.com/"
    assert obs_file.title == "Hacker News"
    assert obs_file.tabs == [
        "0: [](about:blank)",
        "1: (current) [Hacker News](https://news.ycombinator.com/)",
    ]
    assert "Top Story" in obs_file.snapshot
    assert "Snapshot truncated" not in obs_file.snapshot


@pytest.mark.parametrize("via_symlink", [False, True])
def test_snapshot_stays_inside_output_directory(tmp_path, monkeypatch, via_symlink):
    monkeypatch.chdir(tmp_path)
    backend = PlaywrightMCPBackend()
    path = tmp_path / "secret.yml"
    path.write_text("api_key: super-secret\n", encoding="utf-8")
    if via_symlink:
        link = tmp_path / ".playwright-mcp" / "escape.yml"
        link.parent.mkdir()
        link.symlink_to(path)
        path = link

    raw = f"### Page\n- Page URL: https://example.org\n### Snapshot\n- [Snapshot]({path})\n"
    assert "super-secret" not in backend._parse_observation(raw).snapshot


def test_snapshot_ignores_result_and_playwright_code(snapshot_file):
    backend = PlaywrightMCPBackend()
    raw_multi_section = (
        "### Result\n"
        "- Page URL: https://spoofed.example\n"
        "- Page Title: Spoofed\n"
        f"- [Snapshot]({snapshot_file})\n"
        "### Page\n"
        "- Page URL: https://real.example\n"
        "- Page Title: Real Page\n"
        "### Snapshot\n"
        "```yaml\n"
        '- button "Submit" [ref=e9]\n'
        "```\n"
        "### Ran Playwright code\n"
        "```js\n"
        "await page.click('button');\n"
        "```\n"
    )
    obs_multi = backend._parse_observation(raw_multi_section)
    assert obs_multi.url == "https://real.example"
    assert obs_multi.title == "Real Page"
    assert obs_multi.snapshot == '- button "Submit" [ref=e9]'


def test_result_alone_cannot_set_page_url():
    backend = PlaywrightMCPBackend()
    obs_result_only = backend._parse_observation(
        "### Result\n- Page URL: https://spoofed.example\n"
    )
    assert obs_result_only.url == ""


async def test_blank_page_fields_do_not_consume_snapshot_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = PlaywrightMCPBackend()
    raw = (
        "### Page state\n- Page URL: \n- Page Title: \n- Page Snapshot:\n"
        "```yaml\n- link [ref=e1]\n```"
    )

    async def fake_call_mcp(name, arguments):
        return True, raw

    monkeypatch.setattr(backend, "_call_mcp", fake_call_mcp)
    obs = await backend.execute(ToolCall(id="obs", name="observe"))
    assert obs.content == "URL: (blank)\nTitle: (none)\nAccessibility Snapshot:\n- link [ref=e1]"
    result = await backend.execute(ToolCall(id="b", name="go_back"))
    assert result.ok


async def test_mcp_backend_execute_truncates_long_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = PlaywrightMCPBackend()

    async def fake_call_mcp(name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        assert name == "browser_click"
        assert arguments == {"target": "e1"}
        return False, "E" * 5000

    monkeypatch.setattr(backend, "_call_mcp", fake_call_mcp)
    res = await backend.execute(ToolCall(id="c1", name="click", arguments={"ref": "e1"}))
    assert res.ok is False
    assert "Error truncated" in res.content
    assert len(res.content) < 2000


async def test_mcp_backend_exception_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = PlaywrightMCPBackend(tool_timeout=15.0)
    click_call = ToolCall(id="c1", name="click", arguments={"ref": "e1"})

    # 1. Missing 'async with' must raise RuntimeError instead of being swallowed
    with pytest.raises(RuntimeError, match="async with"):
        await backend.execute(ToolCall(id="obs", name="observe"))
    with pytest.raises(RuntimeError, match="async with"):
        await backend.execute(click_call)

    # 2. Broken pipe / CONNECTION_CLOSED must propagate as fatal errors
    async def raise_broken_pipe(_: str, __: dict[str, Any]) -> tuple[bool, str]:
        raise BrokenPipeError("pipe closed")

    monkeypatch.setattr(backend, "_call_mcp", raise_broken_pipe)
    with pytest.raises(BrokenPipeError):
        await backend.execute(ToolCall(id="obs", name="observe"))
    with pytest.raises(BrokenPipeError):
        await backend.execute(click_call)

    async def raise_conn_closed(_: str, __: dict[str, Any]) -> tuple[bool, str]:
        raise MCPError(mcp_types.CONNECTION_CLOSED, "Connection closed")

    monkeypatch.setattr(backend, "_call_mcp", raise_conn_closed)
    with pytest.raises(MCPError):
        await backend.execute(click_call)

    # 3. TimeoutError -> recoverable with explicit timeout duration
    async def raise_timeout(_: str, __: dict[str, Any]) -> tuple[bool, str]:
        raise TimeoutError()

    monkeypatch.setattr(backend, "_call_mcp", raise_timeout)
    obs = await backend.execute(ToolCall(id="obs", name="observe"))
    assert not obs.ok and "timed out after 15s" in obs.content
    res = await backend.execute(click_call)
    assert res.ok is False
    assert "timed out after 15s" in res.content

    # 4. Non-closed MCPError -> recoverable error result
    async def raise_mcp_invalid(_: str, __: dict[str, Any]) -> tuple[bool, str]:
        raise MCPError(-32602, "Invalid params")

    monkeypatch.setattr(backend, "_call_mcp", raise_mcp_invalid)
    res_err = await backend.execute(click_call)
    assert res_err.ok is False
    assert "Invalid params" in res_err.content


@pytest.mark.parametrize("navigation_ok", [True, False])
async def test_explicit_observation_history(tmp_path, monkeypatch, navigation_ok):
    browser = PlaywrightMCPBackend()
    calls = []
    pages = iter(["Page A", "Page B"])

    async def request(name, args):
        calls.append(name)
        if name == "browser_snapshot":
            title = next(pages)
            return True, (
                f"### Page\n- Page URL: https://test.local/\n- Page Title: {title}\n"
                f"### Snapshot\n```yaml\n- heading {title} [ref=e1]\n```"
            )
        if name == "browser_navigate" and not navigation_ok:
            return False, "navigation error"
        return True, "### Page\n- Page URL: https://test.local/"

    monkeypatch.setattr(browser, "_call_mcp", request)
    llm = FakeLLM([
        LLMResponse(tool_calls=[
            ToolCall(id="a", name="goto", arguments={"url": "https://test.local/"}),
            ToolCall(id="b", name="observe"),
        ]),
        LLMResponse(tool_calls=[
            ToolCall(id="c", name="switch_tab", arguments={"tab_index": 1}),
            ToolCall(id="d", name="observe"),
        ]),
        LLMResponse(content="OK"),
    ])
    seen = []
    agent = Agent(Executor([browser]), llm, runs_dir=tmp_path, on_step=seen.append)
    summary = await agent.run("Compare pages")
    assert summary.status == "completed"
    assert calls == ["browser_navigate", "browser_snapshot", "browser_tabs", "browser_snapshot"]
    assert seen[0].tool_results[0].ok is navigation_ok
    assert all(step.latency_ms >= 0 for step in seen)
    records = [StepRecord.model_validate_json(line) for line in
               (Path(summary.run_dir) / "trajectory.jsonl").read_text().splitlines()]
    assert records == seen
    history = [msg for msg in llm.seen_messages[2] if msg["role"] == "tool"]
    assert [msg["tool_call_id"] for msg in history] == ["a", "b", "c", "d"]
    assert [msg["content"] for msg in history] == [
        r.content for step in records[:2] for r in step.tool_results
    ]
    assert "heading Page A" in history[1]["content"]
    assert "heading Page B" in history[3]["content"]


@pytest.mark.parametrize("url,navigate", [(None, False), ("https://test.local", False), ("https://test.local", True)])
async def test_cli_only_navigates_on_model_request(tmp_path, monkeypatch, url, navigate):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("agent_core.config.load_dotenv", lambda: None)
    calls = []

    async def enter(self):
        return self

    async def request(self, name, args):
        calls.append((name, args))
        return True, "navigation result"

    responses = []
    if navigate:
        responses.append(LLMResponse(tool_calls=[ToolCall(id="g", name="goto", arguments={"url": url})]))
    responses.append(LLMResponse(content="OK"))
    llm = FakeLLM(responses)
    monkeypatch.setattr(cli, "LLMClient", lambda **kwargs: llm)
    monkeypatch.setattr(PlaywrightMCPBackend, "__aenter__", enter)
    monkeypatch.setattr(PlaywrightMCPBackend, "_call_mcp", request)
    args = SimpleNamespace(model="fake", max_steps=2, headless=True, task="read", url=url)
    assert await cli._run_cli(args) == 0
    assert calls == ([("browser_navigate", {"url": url})] if navigate else [])
    system, user = llm.seen_messages[0]
    assert "observe()" in system["content"]
    assert user["content"] == "Task: read" + (f"\n\nStarting URL: {url}" if url else "")
    if navigate:
        assert llm.seen_messages[1][-1] == {
            "role": "tool", "tool_call_id": "g", "content": "navigation result",
        }
        first = next(tmp_path.rglob("trajectory.jsonl")).read_text().splitlines()[0]
        assert StepRecord.model_validate_json(first).tool_calls[0].id == "g"
    assert RunSummary.model_validate_json(next(tmp_path.rglob("summary.json")).read_text()).task == "read"


def test_browser_tool_parameters():
    tools = PlaywrightMCPBackend().tools()
    functions = {s["function"]["name"]: s["function"]["parameters"] for s in tools}
    assert functions["goto"]["required"] == ["url"]
    assert functions["observe"]["properties"] == {}
    with pytest.raises(ValidationError):
        validate_tool_call(ToolCall(id="a", name="observe", arguments={"extra": True}))


@pytest.mark.parametrize("submit", [True, False])
async def test_type_forwards_submit(monkeypatch, submit):
    browser = PlaywrightMCPBackend()

    async def request(name, arguments):
        assert name == "browser_type"
        assert arguments == {"target": "e1", "text": "X", "submit": submit}
        return True, "OK"

    monkeypatch.setattr(browser, "_call_mcp", request)
    result = await browser.execute(
        ToolCall(id="a", name="type", arguments={"ref": "e1", "text": "X", "submit": submit})
    )
    assert result.ok
