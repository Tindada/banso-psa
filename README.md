# agent-core

A Python 3.12+ agent loop with pluggable tools. Install the core with `uv sync`. The core does not need MCP, Node.js or a browser.

## Add a tool provider

A provider exposes tool schemas and executes individual calls. The application owns the provider's lifetime. This example runs locally without an API key.

```python
import asyncio
from pydantic import BaseModel, ValidationError
from agent_core import Executor
from agent_core.models import ToolCall, ToolResult
from agent_core.tools import tool_schema


class EchoArgs(BaseModel):
    text: str


class Echo:
    def tools(self):
        return [tool_schema("echo", "Repeat text.", EchoArgs)]

    async def execute(self, call: ToolCall) -> ToolResult:
        try:
            text = EchoArgs.model_validate(call.arguments).text
        except ValidationError as exc:
            return ToolResult(tool_call_id=call.id, name=call.name, ok=False, content=str(exc))
        return ToolResult(tool_call_id=call.id, name=call.name, ok=True, content=text)


executor = Executor([Echo()])
call = ToolCall(id="1", name="echo", arguments={"text": "hello"})
batch = asyncio.run(executor.execute_batch([call]))
print(batch.results[0].content)
```

For a full run, configure a tool-capable model and use the same executor.

```python
from agent_core import Agent
from agent_core.config import AgentConfig
from agent_core.llm import LLMClient

cfg = AgentConfig.from_env()
llm = LLMClient(model=cfg.model, api_key=cfg.api_key, api_base=cfg.api_base)
summary = asyncio.run(Agent(executor=executor, llm=llm).run("Echo hello"))
print(summary.final_answer)
```

[Agent](src/agent_core/agent.py) builds messages from the task and full history. [Executor](src/agent_core/executor.py) routes each call by name, in order. Names must be unique. The first reply without tool calls ends the run. Its text becomes the final answer (empty if absent). A reply containing both text and tool calls continues the loop. Ordinary failures return an error message and the batch continues. A raised exception ends the run and preserves earlier results. Wait for a new turn before making decisions that depend on a tool result.

## Browser plugin

Install Node.js with `npx` and Chrome. Run `uv sync --extra browser` to install the Python MCP client. Copy `.env.example` to `.env` and configure `LLM_MODEL`, `LLM_API_KEY` and optionally `LLM_API_BASE`.

```bash
uv run --extra browser browser-agent "Find the top story and its link" \
  --url https://news.ycombinator.com --headless
```

The CLI starts Playwright MCP and passes `--url` to the model as a starting URL. Navigation occurs only when the model calls `goto`, so the call and result appear in the trace. Use `--model` to override the configured model and `--max-steps` to change the default of 20. Omit `--headless` for a visible window.

The model requests snapshots explicitly with `observe()`. It can batch `goto` and `observe`, then use the new element refs on the next turn. All results are replayed, so repeated observations can fill the context window. Each snapshot retains the existing 15,000-character limit.

Exit codes are 0 for completion, 1 for failure or the step limit, 2 for argument or configuration errors, and 130 for interruption.

## Migration and traces

- Replace `browser_agent.core.agent.BrowserAgent` with `agent_core.Agent`. Pass an `Executor([provider])` in place of the browser. The CLI name remains `browser-agent`.
- The browser provider is `agent_core.plugins.browser.mcp_backend.PlaywrightMCPBackend`. Use it inside `async with` and pass browser instructions through `SimpleContextBuilder(system_prompt=..., user_context=...)` as shown in the [CLI](src/agent_core/plugins/browser/cli.py).
- Each run writes `runs/<run_id>/summary.json` with status, answer or error, duration, usage and cost. In `trajectory.jsonl`, read the `content` of results named `observe` in `tool_results`. New traces omit the former `observation` and `url_after` fields. Existing logs stay unchanged.

## Tests

Run `uv run pytest` for the base installation or `uv run --extra browser pytest` for the full suite. Tests use simulated model responses and browser calls.
