"""FastAPI backend: chat API, approval API and the web chat UI."""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import Agent, AgentReply, PendingApprovalError, Session
from .config import Settings, get_settings
from .llm import build_llm
from .mcp_tools import MCPToolGateway

log = logging.getLogger("assistant")
WEB_DIR = Path(os.getenv("WEB_DIR", str(Path(__file__).resolve().parent.parent / "web")))


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str = Field(min_length=1, max_length=4000)


class ApproveRequest(BaseModel):
    session_id: str
    approved: bool


class ToolEventOut(BaseModel):
    name: str
    arguments: dict[str, Any]
    ok: bool
    result: str


class PendingActionOut(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    tool_events: list[ToolEventOut]
    pending_actions: list[PendingActionOut]


class SessionStore:
    """In-memory sessions with a size cap. Swap for Redis or Cosmos DB in production."""

    def __init__(self, max_sessions: int) -> None:
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._locks: dict[str, asyncio.Lock] = {}
        self._max = max_sessions

    def get_or_create(self, session_id: str | None) -> Session:
        if session_id and session_id in self._sessions:
            self._sessions.move_to_end(session_id)
            return self._sessions[session_id]
        session = Session(id=session_id or uuid.uuid4().hex)
        self._sessions[session.id] = session
        while len(self._sessions) > self._max:
            old, _ = self._sessions.popitem(last=False)
            self._locks.pop(old, None)
        return session

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def lock(self, session_id: str) -> asyncio.Lock:
        return self._locks.setdefault(session_id, asyncio.Lock())


def _to_response(session: Session, result: AgentReply) -> ChatResponse:
    return ChatResponse(
        session_id=session.id,
        reply=result.reply,
        tool_events=[ToolEventOut(**vars(e)) for e in result.events],
        pending_actions=[PendingActionOut(id=c.id, name=c.name, arguments=c.arguments) for c in result.pending],
    )


def create_app(agent: Agent | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    if agent is None:
        agent = Agent(
            llm=build_llm(settings),
            gateway=MCPToolGateway(settings.mcp_server_url, settings.mcp_api_key),
            max_rounds=settings.max_tool_rounds,
            require_approval=settings.require_approval_for_writes,
        )
    store = SessionStore(settings.max_sessions)
    app = FastAPI(title="ServiceNow MCP Assistant", version="1.0.0")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "llm_provider": settings.llm_provider}

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest) -> ChatResponse:
        session = store.get_or_create(body.session_id)
        async with store.lock(session.id):
            try:
                result = await agent.send(session, body.message.strip())
            except PendingApprovalError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except Exception as exc:  # keep provider and network details out of the response
                log.exception("chat failed")
                raise HTTPException(status_code=502, detail="The assistant could not complete the request.") from exc
        return _to_response(session, result)

    @app.post("/api/approve", response_model=ChatResponse)
    async def approve(body: ApproveRequest) -> ChatResponse:
        session = store.get(body.session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Unknown session.")
        async with store.lock(session.id):
            try:
                result = await agent.resolve(session, body.approved)
            except PendingApprovalError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except Exception as exc:
                log.exception("approval failed")
                raise HTTPException(status_code=502, detail="The assistant could not complete the request.") from exc
        return _to_response(session, result)

    if WEB_DIR.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


def app_factory() -> FastAPI:
    """Entry point for ``uvicorn backend.main:app_factory --factory``."""
    logging.basicConfig(level=logging.INFO)
    return create_app()
