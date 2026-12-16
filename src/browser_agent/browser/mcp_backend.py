from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from pathlib import Path
import re
from typing import Any

from mcp import ClientSession, StdioServerParameters, types as mcp_types
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import MCPError
from pydantic import ValidationError

from browser_agent.models import Observation, ToolCall, ToolResult

from .base import BrowserBackend
from .tools import (
    ClickArgs,
    GoBackArgs,
    GotoArgs,
    PressKeyArgs,
    ScrollArgs,
    SwitchTabArgs,
    TypeArgs,
    get_openai_tools,
    validate_tool_call,
)

MAX_SNAPSHOT_CHARS = 15_000
MAX_ERROR_CHARS = 1_500
DEFAULT_MCP_PACKAGE = "@playwright/mcp@0.0.87"

_URL_RE = re.compile(r"^- Page URL:\s*(.+)$", re.MULTILINE)
_TITLE_RE = re.compile(r"^- Page Title:\s*(.+)$", re.MULTILINE)
_SCROLL_RESULT_RE = re.compile(r"Scrolled\. scrollY=\d+/\d+")
_SNAPSHOT_FILE_RE = re.compile(r"^- \[Snapshot\]\(([^)]+\.ya?ml)\)$", re.MULTILINE)


def _split_sections(raw_text: str) -> list[tuple[str, str]]:
    """Split @playwright/mcp Markdown output into (heading, body) sections."""
    sections: list[tuple[str, str]] = []
    current_heading: str | None = None
    current_lines: list[str] = []
    in_fence = False

    for line in raw_text.splitlines():
        if line.startswith("```"):
            in_fence = not in_fence
        if not in_fence and line.startswith("### "):
            if current_heading is not None:
                sections.append((current_heading, "\n".join(current_lines).strip()))
            current_heading = line[4:].strip()
            current_lines = []
            continue
        if current_heading is not None:
            current_lines.append(line)

    if current_heading is not None:
        sections.append((current_heading, "\n".join(current_lines).strip()))
    return sections


def _extract_yaml_block(section_body: str) -> str | None:
    """Extract a ```yaml ... ``` fenced block from a single section."""
    lines = section_body.splitlines()
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.strip() == "```yaml":
            start_idx = idx + 1
            break
    if start_idx is None:
        return None

    for idx in range(len(lines) - 1, start_idx - 1, -1):
        if lines[idx].strip() == "```":
            return "\n".join(lines[start_idx:idx]).strip()
    return None


def _extract_page_meta(raw_text: str) -> tuple[str, str]:
    """Extract (url, title) from the Page section of @playwright/mcp Markdown output."""
    page_body = ""
    for heading, body in _split_sections(raw_text):
        if heading.lower() in ("page", "page state"):
            page_body = body
    if not page_body:
        return "", ""
    url_match = _URL_RE.search(page_body)
    title_match = _TITLE_RE.search(page_body)
    url = url_match.group(1).strip() if url_match else ""
    title = title_match.group(1).strip() if title_match else ""
    return url, title


def _extract_text_content(mcp_result: Any) -> str:
    """Join text blocks from an MCP CallToolResult."""
    parts: list[str] = []
    for item in getattr(mcp_result, "content", []) or []:
        text = getattr(item, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts).strip()


class PlaywrightMCPBackend(BrowserBackend):
    """BrowserBackend backed by Microsoft's official @playwright/mcp server over stdio."""

    def __init__(
        self,
        headless: bool = False,
        init_timeout: float = 60.0,
        tool_timeout: float = 30.0,
    ) -> None:
        self.headless = headless
        self.init_timeout = init_timeout
        self.tool_timeout = tool_timeout
        self._output_dir = Path(".playwright-mcp").resolve()
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    async def __aenter__(self) -> PlaywrightMCPBackend:
        args = ["-y", DEFAULT_MCP_PACKAGE, "--output-dir", str(self._output_dir)]
        if self.headless:
            args.append("--headless")

        server = StdioServerParameters(command="npx", args=args)
        stack = AsyncExitStack()
        try:
            read, write = await stack.enter_async_context(stdio_client(server))
            session = await stack.enter_async_context(ClientSession(read, write))
            await asyncio.wait_for(session.initialize(), timeout=self.init_timeout)
        except BaseException:
            await stack.aclose()
            raise

        self._stack = stack
        self._session = session
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
            self._session = None

    def _require_session(self) -> ClientSession:
        if self._session is None:
            raise RuntimeError("PlaywrightMCPBackend must be used inside 'async with'")
        return self._session

    async def _call_mcp(self, name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        session = self._require_session()
        result = await asyncio.wait_for(
            session.call_tool(name, arguments),
            timeout=self.tool_timeout,
        )
        text = _extract_text_content(result)
        return (not bool(result.is_error)), text

    def _read_snapshot_file(self, raw_path: str) -> str | None:
        """Read a snapshot file only if it resolves inside self._output_dir."""
        try:
            candidate = Path(raw_path.strip()).resolve()
            if not candidate.is_relative_to(self._output_dir) or not candidate.is_file():
                return None
            return candidate.read_text(encoding="utf-8").strip()
        except OSError:
            return None

    def _parse_observation(
        self,
        raw_text: str,
        max_chars: int = MAX_SNAPSHOT_CHARS,
    ) -> Observation:
        """Parse @playwright/mcp Markdown output into a structured Observation."""
        page_body = ""
        tabs_body = ""
        snapshot_section = ""

        for heading, body in _split_sections(raw_text):
            key = heading.lower()
            if key in ("page", "page state"):
                page_body = body
            elif key == "open tabs":
                tabs_body = body
            elif key == "snapshot" or key.startswith("snapshot "):
                snapshot_section = body

        url_match = _URL_RE.search(page_body) if page_body else None
        title_match = _TITLE_RE.search(page_body) if page_body else None
        url = url_match.group(1).strip() if url_match else ""
        title = title_match.group(1).strip() if title_match else ""

        snapshot_source = snapshot_section or page_body
        yaml_block = _extract_yaml_block(snapshot_source) if snapshot_source else None
        if yaml_block is not None:
            snapshot_body = yaml_block
        else:
            file_match = _SNAPSHOT_FILE_RE.search(snapshot_source) if snapshot_source else None
            snapshot_body = raw_text.strip()
            if file_match:
                file_content = self._read_snapshot_file(file_match.group(1))
                if file_content is not None:
                    snapshot_body = file_content

        raw_length = len(snapshot_body)
        truncated = raw_length > max_chars
        if truncated:
            snapshot_body = (
                snapshot_body[:max_chars]
                + "\n... [Snapshot truncated due to length; use scroll to inspect more]"
            )

        tabs = [
            line[2:].strip()
            for line in tabs_body.splitlines()
            if line.startswith("- ") and line[2:].strip()
        ]

        return Observation(
            url=url,
            title=title,
            snapshot=snapshot_body,
            raw_length=raw_length,
            truncated=truncated,
            tabs=tabs,
        )

    def tools(self) -> list[dict[str, Any]]:
        return get_openai_tools()

    async def observe(self) -> Observation:
        try:
            ok, text = await self._call_mcp("browser_snapshot", {})
        except TimeoutError:
            return Observation(
                snapshot=f"[Failed to capture snapshot: timed out after {self.tool_timeout:.0f}s]"
            )
        except MCPError as exc:
            if exc.code == mcp_types.CONNECTION_CLOSED:
                raise
            return Observation(
                snapshot=f"[Failed to capture snapshot ({exc.code}): {exc.message}]"
            )
        if not ok:
            return Observation(snapshot=f"[Failed to capture snapshot: {text}]")
        return self._parse_observation(text)

    async def execute(self, call: ToolCall) -> ToolResult:
        try:
            parsed = validate_tool_call(call)
        except (ValidationError, ValueError) as exc:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                ok=False,
                content=f"Invalid tool arguments: {exc}",
            )

        mcp_name, mcp_args = self._translate(parsed)
        try:
            ok, raw_text = await self._call_mcp(mcp_name, mcp_args)
        except TimeoutError:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                ok=False,
                content=f"Tool '{mcp_name}' timed out after {self.tool_timeout:.0f}s.",
            )
        except MCPError as exc:
            if exc.code == mcp_types.CONNECTION_CLOSED:
                raise
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                ok=False,
                content=f"MCP error ({exc.code}): {exc.message}",
            )

        if not ok:
            error_text = raw_text or f"MCP tool '{mcp_name}' returned an error."
            if len(error_text) > MAX_ERROR_CHARS:
                error_text = error_text[:MAX_ERROR_CHARS] + "\n... [Error truncated]"
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                ok=False,
                content=error_text,
            )

        url, title = _extract_page_meta(raw_text)
        if url:
            scroll_match = _SCROLL_RESULT_RE.search(raw_text) if isinstance(parsed, ScrollArgs) else None
            prefix = scroll_match.group(0) if scroll_match else "OK"
            summary = f"{prefix} | url={url} | title={title}"
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                ok=True,
                content=summary,
                url_after=url,
            )

        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            ok=True,
            content=raw_text[:500] if raw_text else "OK",
        )

    @staticmethod
    def _translate(parsed: Any) -> tuple[str, dict[str, Any]]:
        if isinstance(parsed, GotoArgs):
            return "browser_navigate", {"url": parsed.url}
        if isinstance(parsed, ClickArgs):
            return "browser_click", {"target": parsed.ref}
        if isinstance(parsed, TypeArgs):
            return "browser_type", {
                "target": parsed.ref,
                "text": parsed.text,
                "submit": parsed.submit,
            }
        if isinstance(parsed, PressKeyArgs):
            return "browser_press_key", {"key": parsed.key}
        if isinstance(parsed, ScrollArgs):
            delta = parsed.amount if parsed.direction == "down" else -parsed.amount
            fn = (
                f"() => {{ window.scrollBy({{top: {delta}, behavior: 'instant'}}); "
                "return `Scrolled. scrollY=${Math.round(window.scrollY)}/` + "
                "`${Math.max(0, document.documentElement.scrollHeight - window.innerHeight)}`; }"
            )
            return "browser_evaluate", {"function": fn}
        if isinstance(parsed, GoBackArgs):
            return "browser_navigate_back", {}
        if isinstance(parsed, SwitchTabArgs):
            return "browser_tabs", {"action": "select", "index": parsed.tab_index}
        raise ValueError(f"Unsupported tool args: {type(parsed).__name__}")
