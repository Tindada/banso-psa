"""Public Web representations of committed trace events."""

from banso_psa.core.models import Event, RunFinished, StepRecord, UserMessage


def _sdk_call(call: dict) -> dict:
    fields = ("name", "duration_ms", "ok", "result_type", "result_length", "error")
    args = call.get("args", {})
    return {
        **{key: call[key] for key in fields if key in call},
        "args": {key: args[key] for key in ("query", "count", "url", "content") if key in args},
    }


def serialize_step(step: StepRecord) -> dict:
    results = {result.tool_call_id: result for result in step.tool_results}
    tools = []
    for call in step.tool_calls:
        result = results.get(call.id)
        tools.append({
            "name": call.name,
            "code": call.arguments.get("code") if call.name == "exec" else None,
            "ok": result.ok if result else None,
            "output": result.content if result else None,
            "sdk_calls": [_sdk_call(sdk) for sdk in result.meta.get("sdk_calls", [])] if result else [],
        })
    return {
        "step": step.step,
        "content": step.assistant_content,
        "latency_ms": step.latency_ms,
        "tools": tools,
    }


def serialize_history(history: tuple[Event, ...]) -> list[dict]:
    messages = []
    steps = {}
    for event in history:
        if isinstance(event, UserMessage) and event.source == "user":
            messages.append({"role": "user", "content": event.content})
        elif isinstance(event, StepRecord) and event.tool_calls:
            # A tool-free final reply is already represented by RunFinished.
            steps.setdefault(event.run_id, []).append(serialize_step(event))
        elif isinstance(event, RunFinished):
            text = event.final_answer or "The agent returned no text."
            if event.status == "interrupted":
                text = "Stopped"
            elif event.status != "completed":
                text = f"Task incomplete ({event.status}). Check the logs in runs/web."
            message = {"role": "assistant", "content": text}
            if run_steps := steps.pop(event.run_id, None):
                message.update(run_id=event.run_id, steps=run_steps, duration_s=event.duration_s)
            messages.append(message)
    return messages
