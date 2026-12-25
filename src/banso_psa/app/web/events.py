"""Public Web representations of committed trace events."""

import asyncio
import json
from collections.abc import AsyncIterator

from banso_psa.app.web.sessions import SessionHistoryError, SessionManager
from banso_psa.core.models import Event, RunFinished, RunStarted, StepRecord, UserMessage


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


def _answer(event: RunFinished) -> str:
    text = event.final_answer or "The agent returned no text."
    if event.status == "interrupted":
        text = "Stopped"
    elif event.status != "completed":
        text = f"Task incomplete ({event.status}). Check the logs in runs/web."
    return text


def serialize_event(event: Event) -> dict | None:
    """Public payload shared by live updates and history, excluding the run ID."""
    if isinstance(event, RunStarted):
        return {"started_at": event.timestamp}
    if isinstance(event, StepRecord) and event.tool_calls:
        return serialize_step(event)
    if isinstance(event, RunFinished):
        return {"status": event.status, "final_answer": _answer(event), "duration_s": event.duration_s}
    return None


def serialize_history(history: tuple[Event, ...]) -> dict:
    messages = []
    active = None
    last_run = None
    for event in history:
        if isinstance(event, UserMessage) and event.source == "user":
            messages.append({"role": "user", "content": event.content})
            continue
        data = serialize_event(event)
        if data is None:
            continue
        if isinstance(event, RunStarted):
            active = {"run_id": event.run_id, **data, "steps": []}
        elif isinstance(event, StepRecord):
            if active and active["run_id"] == event.run_id:
                active["steps"].append(data)
        elif isinstance(event, RunFinished):
            last_run = {"run_id": event.run_id, "status": data["status"]}
            message = {"role": "assistant", "content": data["final_answer"], "duration_s": data["duration_s"]}
            if active and active["run_id"] == event.run_id and active["steps"]:
                message.update(run_id=event.run_id, steps=active["steps"])
            messages.append(message)
            active = None
    return {"messages": messages, "active_run": active, "last_run": last_run, "cursor": len(history)}


def _frame(name: str, **data) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {name}\ndata: {payload}\n\n"


async def stream_events(manager: SessionManager, session_id: str, cursor: int) -> AsyncIterator[str]:
    """Replay from the snapshot cursor, follow the current task, then close at idle."""
    previous_state = None
    with manager.subscribe(session_id) as changed:
        while True:
            changed.clear()
            try:
                history, busy = await manager.history(session_id)
            except (KeyError, SessionHistoryError):
                yield _frame("session_error", message=manager.error(session_id) or "Chat unavailable.")
                return
            if error := manager.error(session_id):
                yield _frame("session_error", message=error)
                return
            if cursor > len(history):
                yield _frame("reset")
                return

            interruptible = manager.can_interrupt(session_id)
            for event in history[cursor:]:
                data = serialize_event(event)
                if data is not None:
                    yield _frame(event.type, run_id=event.run_id, **data)

            cursor = len(history)
            if previous_state != (busy, interruptible):
                yield _frame("session_state", busy=busy, interruptible=interruptible, cursor=cursor)
                previous_state = (busy, interruptible)
            if not busy:
                return
            while not changed.is_set():
                try:
                    await asyncio.wait_for(changed.wait(), timeout=15)
                except TimeoutError:
                    yield ": keep-alive\n\n"
