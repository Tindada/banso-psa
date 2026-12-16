from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from browser_agent.browser.tools import validate_tool_call
from browser_agent.context.builder import SimpleContextBuilder
from browser_agent.llm.client import LLMClient
from browser_agent.models import Observation, StepRecord


def test_context_builder_never_emits_consecutive_user_messages() -> None:
    builder = SimpleContextBuilder()
    obs = Observation(
        url="https://a.example",
        title="A",
        snapshot="- link [ref=e1]",
        tabs=["0: (current) [A](https://a.example)", "1: [B](https://b.example)"],
    )

    # Step 1: single user message combining task and page state
    step1_msgs = builder.build("Find title", [], obs)
    assert [m["role"] for m in step1_msgs] == ["system", "user"]
    assert "Task: Find title" in step1_msgs[1]["content"]
    assert "Open Tabs:" in step1_msgs[1]["content"]
    assert "1: [B](https://b.example)" in step1_msgs[1]["content"]
    assert "Accessibility Snapshot:" in step1_msgs[1]["content"]

    # After a step with no tool calls: reminder and new observation merged into one user message
    no_tool_step = StepRecord(step=1, assistant_content="Thinking without tool")
    step2_msgs = builder.build("Find title", [no_tool_step], obs)
    roles = [m["role"] for m in step2_msgs]
    for a, b in zip(roles, roles[1:]):
        assert not (a == "user" and b == "user")
    assert "No tool was called" in step2_msgs[-1]["content"]
    assert "Accessibility Snapshot:" in step2_msgs[-1]["content"]


async def test_llm_client_tool_call_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_raw = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Testing edge cases",
                    reasoning_content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="c_blank",
                            function=SimpleNamespace(name="go_back", arguments="   \n"),
                        ),
                        SimpleNamespace(
                            id="c_bad",
                            function=SimpleNamespace(name="goto", arguments='{"url": "https://a.com'),
                        ),
                        SimpleNamespace(
                            id="c_list",
                            function=SimpleNamespace(name="click", arguments='["e1"]'),
                        ),
                        SimpleNamespace(
                            id="c_valid",
                            function=SimpleNamespace(name="click", arguments='{"ref":  "e1"}'),
                        ),
                    ],
                )
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            prompt_tokens_details=SimpleNamespace(cached_tokens=7),
        ),
    )

    async def fake_acompletion(**_: Any) -> Any:
        return fake_raw

    monkeypatch.setattr("browser_agent.llm.client.litellm.acompletion", fake_acompletion)
    monkeypatch.setattr("browser_agent.llm.client.litellm.completion_cost", lambda **_: 0.0)

    client = LLMClient(model="deepseek/deepseek-flash")
    resp = await client.complete(messages=[], tools=[])
    assert len(resp.tool_calls) == 4
    valid = resp.tool_calls[3]
    assert valid.arguments == {"ref": "e1"}
    assert valid.raw_arguments == '{"ref":  "e1"}'
    assert valid.parse_error is None
    assert resp.usage.cached_tokens == 7

    # 1. Whitespace-only arguments -> {}
    tc0 = resp.tool_calls[0]
    assert tc0.id == "c_blank"
    assert tc0.arguments == {}
    assert tc0.raw_arguments == "{}"
    assert tc0.parse_error is None
    validate_tool_call(tc0)

    # 2. Malformed JSON -> explicit parse_error, safe raw_arguments="{}"
    tc1 = resp.tool_calls[1]
    assert tc1.id == "c_bad"
    assert tc1.arguments == {}
    assert tc1.raw_arguments == "{}"
    assert tc1.parse_error is not None
    assert "Malformed JSON arguments" in tc1.parse_error
    with pytest.raises(ValueError, match="Malformed JSON arguments"):
        validate_tool_call(tc1)

    # 3. Non-dict JSON -> explicit parse_error
    tc2 = resp.tool_calls[2]
    assert tc2.id == "c_list"
    assert tc2.arguments == {}
    assert tc2.raw_arguments == "{}"
    assert tc2.parse_error is not None
    assert "JSON object" in tc2.parse_error
    with pytest.raises(ValueError, match="JSON object"):
        validate_tool_call(tc2)

    # 4. Missing tool_call id rejected by ToolCall Pydantic validation
    fake_raw.choices[0].message.tool_calls[0].id = ""
    with pytest.raises(ValidationError):
        await client.complete(messages=[], tools=[])
