# CLI commands

Follow the [setup instructions](../README.md#quick-start). Browser tasks also require Chrome and Node.js with `npx`. Only Search as Code needs the search and fetch keys.

## Single tasks

```bash
uv run --extra search search-agent "Find the DeepSearchQA dataset size and cite the source"
uv run --extra browser browser-agent "Find the top story and its link" \
  --url https://news.ycombinator.com --headless
```

## Interactive chat

```bash
uv run --extra search agent-chat
uv run --extra browser agent-chat browser --url https://news.ycombinator.com --headless
```

Chat keeps history and tool state until you enter `/exit` or press Ctrl+D. Omit `--headless` to watch Chrome.

All three commands read `LLM_MODEL` from the environment or `.env` and accept `--max-steps` (default 20 per turn). To override the model for one run on macOS or Linux, use `LLM_MODEL=deepseek/deepseek-flash uv run --extra search agent-chat`.

Traces are saved to `runs/cli/<session_id>/events.jsonl`. Search and fetch charges are separate from the displayed model cost.
