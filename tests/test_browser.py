from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from mcp import types as mcp_types
from mcp.shared.exceptions import MCPError
from pydantic import ValidationError

from browser_agent.browser.mcp_backend import PlaywrightMCPBackend
from browser_agent.browser.tools import validate_tool_call
from browser_agent.models import ToolCall


def test_browser_tool_validation() -> None:
    valid = validate_tool_call(ToolCall(id="1", name="click", arguments={"ref": "e5"}))
    assert valid.ref == "e5"  # type: ignore[attr-defined]

    # Missing required field
    with pytest.raises(ValidationError):
        validate_tool_call(ToolCall(id="2", name="click", arguments={}))

    # Extra/malformed JSON error keys must be rejected even on parameterless tools
    with pytest.raises(ValidationError):
        validate_tool_call(
            ToolCall(id="3", name="go_back", arguments={"__json_error__": "bad json"})
        )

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


async def test_browser_rejects_agent_done_tool() -> None:
    browser = PlaywrightMCPBackend()
    result = await browser.execute(ToolCall(id="d", name="done", arguments={"answer": "x"}))
    assert not result.ok and "Unknown tool" in result.content


def test_parse_mcp_observation_with_embedded_fences_and_truncation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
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
    assert obs_full.truncated is False

    obs_trunc = backend._parse_observation(raw, max_chars=20)
    assert obs_trunc.truncated is True
    assert "Snapshot truncated" in obs_trunc.snapshot

    # File-referenced snapshot (used by @playwright/mcp@0.0.87 for large pages)
    allowed_dir = tmp_path / ".playwright-mcp"
    allowed_dir.mkdir()
    snap_file = allowed_dir / "page.yml"
    snap_file.write_text('- link "Top Story" [ref=f1e40]\n', encoding="utf-8")
    raw_ref = (
        "### Open tabs\n"
        "- 0: [](about:blank)\n"
        "- 1: (current) [Hacker News](https://news.ycombinator.com/)\n"
        "### Page\n"
        "- Page URL: https://news.ycombinator.com/\n"
        "- Page Title: Hacker News\n"
        "### Snapshot r1\n"
        f"- [Snapshot]({snap_file})\n"
    )
    obs_file = backend._parse_observation(raw_ref, max_chars=5000)
    assert obs_file.url == "https://news.ycombinator.com/"
    assert obs_file.title == "Hacker News"
    assert obs_file.tabs == [
        "0: [](about:blank)",
        "1: (current) [Hacker News](https://news.ycombinator.com/)",
    ]
    assert "Top Story" in obs_file.snapshot
    assert obs_file.truncated is False

    # Path traversal / outside-directory YAML files and escaping symlinks must be rejected
    secret_file = tmp_path / "secret.yml"
    secret_file.write_text("api_key: super-secret\n", encoding="utf-8")
    raw_outside = f"### Page\n- Page URL: https://evil.example\n### Snapshot\n- [Snapshot]({secret_file})\n"
    obs_outside = backend._parse_observation(raw_outside)
    assert "super-secret" not in obs_outside.snapshot

    escape_link = allowed_dir / "escape.yml"
    escape_link.symlink_to(secret_file)
    raw_symlink = f"### Page\n- Page URL: https://evil.example\n### Snapshot\n- [Snapshot]({escape_link})\n"
    obs_symlink = backend._parse_observation(raw_symlink)
    assert "super-secret" not in obs_symlink.snapshot

    # Subsequent fenced code blocks in later sections must not be swallowed into snapshot,
    # and Result section text must not spoof Page URL / Title / Snapshot.
    raw_multi_section = (
        "### Result\n"
        "- Page URL: https://spoofed.example\n"
        "- Page Title: Spoofed\n"
        f"- [Snapshot]({snap_file})\n"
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
    assert "Ran Playwright code" not in obs_multi.snapshot
    assert "page.click" not in obs_multi.snapshot

    # Result-only output with spoofed Page URL must not yield a parsed URL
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
    obs = await backend.observe()
    assert (obs.url, obs.title, obs.snapshot) == ("", "", "- link [ref=e1]")
    result = await backend.execute(ToolCall(id="b", name="go_back"))
    assert result.ok and result.url_after is None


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
        await backend.observe()
    with pytest.raises(RuntimeError, match="async with"):
        await backend.execute(click_call)

    # 2. Broken pipe / CONNECTION_CLOSED must propagate as fatal errors
    async def raise_broken_pipe(_: str, __: dict[str, Any]) -> tuple[bool, str]:
        raise BrokenPipeError("pipe closed")

    monkeypatch.setattr(backend, "_call_mcp", raise_broken_pipe)
    with pytest.raises(BrokenPipeError):
        await backend.observe()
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
    obs = await backend.observe()
    assert "timed out after 15s" in obs.snapshot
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
