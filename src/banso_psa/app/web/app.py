import asyncio
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from banso_psa.app.web.events import serialize_history, stream_events
from banso_psa.app.web.sessions import SessionBusyError, SessionHistoryError, SessionManager

STATIC_DIR = Path(__file__).with_name("static")
IDLE_TIMEOUT = 30 * 60
CLEANUP_INTERVAL = 60


async def cleanup_loop(manager: SessionManager, stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=CLEANUP_INTERVAL)
        except TimeoutError:
            await manager.close_idle(IDLE_TIMEOUT)


@asynccontextmanager
async def lifespan(app: FastAPI):
    manager = SessionManager()
    app.state.manager = manager
    stop = asyncio.Event()
    cleanup = asyncio.create_task(cleanup_loop(manager, stop))
    try:
        yield
    finally:
        stop.set()
        try:
            await cleanup
        finally:
            await manager.close_all()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(STATIC_DIR / "index.html")


class Message(BaseModel):
    content: str = Field(min_length=1)


@contextmanager
def session_errors():
    try:
        yield
    except KeyError as exc:
        raise HTTPException(404, "Chat not found.") from exc
    except SessionHistoryError as exc:
        raise HTTPException(500, "Could not access the chat history. Check events.jsonl.") from exc
    except SessionBusyError as exc:
        raise HTTPException(409, "This chat is busy. Please try again shortly.") from exc
    except ModuleNotFoundError as exc:
        raise HTTPException(503, "Start the server with --extra web --extra search.") from exc
    except ValueError as exc:
        raise HTTPException(503, "Check the model and search settings in .env.") from exc


@app.post("/sessions", status_code=201)
async def create_session(request: Request):
    with session_errors():
        session_id = await request.app.state.manager.create()
    return {"session_id": session_id}


@app.get("/sessions")
async def list_sessions(request: Request, details: bool = False):
    manager = request.app.state.manager
    ids = manager.list_sessions()
    if not details:
        return ids
    summaries = []
    for session_id in ids:
        try:
            title = await manager.title(session_id)
        except KeyError:
            continue
        except SessionHistoryError:
            title = "Chat history unavailable"
        summaries.append({"session_id": session_id, "title": title})
    return summaries


@app.get("/sessions/{session_id}")
async def session_history(session_id: str, request: Request):
    manager = request.app.state.manager
    with session_errors():
        history, busy = await manager.history(session_id)

    return {
        **serialize_history(history),
        "error": manager.error(session_id),
        "busy": busy,
        "interruptible": manager.can_interrupt(session_id),
    }


@app.post("/sessions/{session_id}/interrupt")
async def interrupt_session(session_id: str, request: Request):
    with session_errors():
        return {"accepted": request.app.state.manager.interrupt(session_id)}


@app.post("/sessions/{session_id}/chat", status_code=202)
async def session_chat(session_id: str, message: Message, request: Request):
    with session_errors():
        cursor, title, _ = await request.app.state.manager.start(session_id, message.content)
    return {"cursor": cursor, "title": title}


@app.get("/sessions/{session_id}/events")
async def session_events(session_id: str, request: Request, after: int = Query(0, ge=0)):
    manager = request.app.state.manager
    with session_errors():
        manager.check_exists(session_id)
    return StreamingResponse(
        stream_events(manager, session_id, after),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.delete("/sessions/{session_id}", status_code=204)
async def delete_session(session_id: str, request: Request, confirm: bool = False):
    if not confirm:
        raise HTTPException(400, "Please confirm permanent deletion of this chat.")
    with session_errors():
        try:
            await request.app.state.manager.delete(session_id)
        except OSError as exc:
            raise HTTPException(500, "Could not delete the chat. Check the chat directory and file permissions.") from exc
