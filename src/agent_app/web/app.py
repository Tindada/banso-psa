from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent_app.web.sessions import SessionBusyError, SessionManager
from agent_core.models import RunFinished, UserMessage

STATIC_DIR = Path(__file__).with_name("static")


@asynccontextmanager
async def lifespan(app: FastAPI):
    manager = SessionManager()
    app.state.manager = manager
    try:
        yield
    finally:
        await manager.close_all()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(STATIC_DIR / "index.html")


class Message(BaseModel):
    content: str = Field(min_length=1)


async def open_session(manager: SessionManager) -> str:
    try:
        return await manager.create()
    except ModuleNotFoundError as exc:
        raise HTTPException(503, "请使用 --extra web --extra search 启动服务") from exc
    except ValueError as exc:
        raise HTTPException(503, "请检查 .env 中的模型和搜索配置") from exc


@app.post("/sessions", status_code=201)
async def create_session(request: Request):
    session_id = await open_session(request.app.state.manager)
    return {"session_id": session_id}


@app.get("/sessions")
async def list_sessions(request: Request, details: bool = False):
    manager = request.app.state.manager
    ids = manager.list_sessions()
    if not details:
        return ids
    summaries = []
    for session_id in ids:
        history = manager.get(session_id).trace.history
        title = next((e.content[:32] for e in history if isinstance(e, UserMessage) and e.source == "user"), "")
        summaries.append({"session_id": session_id, "title": title})
    return summaries


@app.get("/sessions/{session_id}")
async def session_history(session_id: str, request: Request):
    try:
        trace = request.app.state.manager.get(session_id).trace
    except KeyError as exc:
        raise HTTPException(404, "会话不存在或已关闭") from exc

    messages = []
    for event in trace.history:
        if isinstance(event, UserMessage) and event.source == "user":
            messages.append({"role": "user", "content": event.content})
        elif isinstance(event, RunFinished):
            text = event.final_answer or "Agent 没有返回文字。"
            if event.status != "completed":
                text = f"任务未完成（{event.status}），请查看 runs/web 中的记录。"
            messages.append({"role": "assistant", "content": text})
    return {"messages": messages, "busy": trace.run_lock.locked()}


@app.post("/sessions/{session_id}/chat")
async def session_chat(session_id: str, message: Message, request: Request):
    try:
        session = request.app.state.manager.get(session_id)
    except KeyError as exc:
        raise HTTPException(404, "会话不存在或已关闭") from exc

    try:
        result = await session.run(message.content)
    except SessionBusyError as exc:
        raise HTTPException(409, "会话正在执行任务或关闭中") from exc

    if result.status != "completed":
        raise HTTPException(502, f"Agent 未完成任务（{result.status}），请查看 runs/web 中的记录")
    return {"message": result.final_answer}


@app.delete("/sessions/{session_id}", status_code=204)
async def close_session(session_id: str, request: Request):
    try:
        await request.app.state.manager.close(session_id)
    except KeyError as exc:
        raise HTTPException(404, "会话不存在或已关闭") from exc
