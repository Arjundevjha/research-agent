"""FastAPI backend server with SSE streaming for Research Agent v2."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import BASE_DIR, Settings, get_settings
from src.engine import ResearchEngine
from src.extractor import PageExtractor
from src.llm import LLMClient
from src.search import SearchOrchestrator
from src.storage import ThreadStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("research-server")


class CreateThreadRequest(BaseModel):
    title: str = Field(default="New Research", max_length=160)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    mode: Literal["quick", "deep"] = Field(default="quick")
    provider: Literal["auto", "groq", "local"] | None = Field(default=None)
    model: str | None = Field(default=None, max_length=200)


def _format_sse(event: str, data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    llm = LLMClient(cfg)
    search = SearchOrchestrator(cfg)
    extractor = PageExtractor()
    store = ThreadStore(cfg.db_path)
    engine = ResearchEngine(cfg, llm, search, extractor, store)

    application = FastAPI(
        title="Research Agent API",
        description="Perplexity-grade multi-source research engine powered by Groq & Local AI",
        version="2.0.0",
    )

    application.state.settings = cfg
    application.state.llm = llm
    application.state.store = store
    application.state.engine = engine

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            f"http://localhost:{cfg.port}",
            f"http://127.0.0.1:{cfg.port}",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/health")
    def health():
        return {"status": "ok", "version": "2.0.0"}

    @application.get("/api/providers")
    async def get_providers():
        return await application.state.llm.check_providers()

    @application.get("/api/threads")
    def list_threads(q: str | None = Query(default=None)):
        return application.state.store.list_threads(query=q)

    @application.post("/api/threads")
    def create_thread(payload: CreateThreadRequest | None = None):
        title = payload.title if payload else "New Research"
        return application.state.store.create_thread(title=title)

    @application.get("/api/threads/{thread_id}")
    def get_thread(thread_id: str):
        thread = application.state.store.get_thread(thread_id)
        if not thread:
            raise HTTPException(status_code=404, detail="Thread not found")
        return thread

    @application.delete("/api/threads/{thread_id}")
    def delete_thread(thread_id: str):
        deleted = application.state.store.delete_thread(thread_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Thread not found")
        return {"deleted": True, "id": thread_id}

    @application.post("/api/threads/{thread_id}/ask")
    async def ask_in_thread(thread_id: str, payload: AskRequest):
        if application.state.store.get_thread(thread_id) is None:
            raise HTTPException(status_code=404, detail="Thread not found")

        async def event_stream():
            try:
                async for ev in application.state.engine.run(
                    thread_id,
                    payload.query,
                    mode=payload.mode,
                    provider=payload.provider,
                    model=payload.model,
                ):
                    yield _format_sse(ev.event, ev.data)
            except Exception:
                logger.exception("Research stream error for thread %s", thread_id)
                yield _format_sse(
                    "error",
                    {"message": "An internal error occurred while processing your request."},
                )

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get("/api/threads/{thread_id}/export", response_class=PlainTextResponse)
    def export_thread(thread_id: str):
        md = application.state.store.export_markdown(thread_id)
        if md is None:
            raise HTTPException(status_code=404, detail="Thread not found")
        return PlainTextResponse(
            content=md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="research_{thread_id}.md"'},
        )

    frontend_dist = Path(BASE_DIR) / "frontend" / "dist"
    if frontend_dist.exists():
        application.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
    else:

        @application.get("/")
        def root():
            return {
                "message": "Research Agent v2 API is running.",
                "frontend": "Run 'cd frontend && npm run build' to compile the web UI.",
            }

    return application


app = create_app()
