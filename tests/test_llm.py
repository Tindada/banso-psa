from types import SimpleNamespace
from unittest.mock import AsyncMock

import litellm
import pytest
from pydantic import ValidationError

from banso_psa.core.llm.client import LLMClient


def tool_call(call_id, name, arguments):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


@pytest.fixture
def complete(monkeypatch):
    async def run(*calls, effort=None):
        message = SimpleNamespace(content="Testing", tool_calls=calls)
        raw = SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=5,
                prompt_tokens_details=SimpleNamespace(cached_tokens=7),
            ),
        )
        monkeypatch.setattr("banso_psa.core.llm.client.litellm.acompletion", AsyncMock(return_value=raw))
        monkeypatch.setattr("banso_psa.core.llm.client.litellm.completion_cost", lambda **_: 0.0)
        client = LLMClient(model="deepseek/deepseek-flash", reasoning_effort=effort)
        return await client.complete(messages=[], tools=[])

    return run


async def test_default_and_disabled_reasoning(complete):
    await complete()
    assert "reasoning_effort" not in litellm.acompletion.await_args.kwargs
    await complete(effort="none")
    assert litellm.acompletion.await_args.kwargs["reasoning_effort"] == "none"


async def test_llm_usage(complete):
    usage = (await complete()).usage
    assert (usage.prompt_tokens, usage.completion_tokens, usage.cached_tokens) == (10, 5, 7)


async def test_llm_preserves_tool_order_and_valid_arguments(complete):
    raw = '{"ref":  "e1"}'
    response = await complete(tool_call("a", "go_back", "   \n"), tool_call("b", "click", raw))
    blank, valid = response.tool_calls
    assert blank.id == "a" and blank.arguments == {} and blank.raw_arguments == "{}"
    assert valid.id == "b" and valid.arguments == {"ref": "e1"} and valid.raw_arguments == raw
    assert blank.parse_error is None and valid.parse_error is None


@pytest.mark.parametrize("raw, expected", [
    ('{"url": "https://a.com', "Malformed JSON arguments"),
    ('["e1"]', "JSON object"),
])
async def test_llm_replaces_invalid_arguments_for_replay(complete, raw, expected):
    response = await complete(tool_call("bad", "click", raw), tool_call("next", "go_back", "{}"))
    invalid, following = response.tool_calls
    assert invalid.id == "bad" and invalid.arguments == {} and invalid.raw_arguments == "{}"
    assert invalid.parse_error and expected in invalid.parse_error
    assert following.id == "next" and following.parse_error is None


async def test_llm_rejects_empty_tool_call_id(complete):
    with pytest.raises(ValidationError) as exc:
        await complete(tool_call("", "go_back", "{}"))
    assert exc.value.errors()[0]["loc"] == ("id",)
