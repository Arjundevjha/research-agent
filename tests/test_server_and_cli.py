"""Tests for FastAPI SSE server endpoints and Rich CLI doctor command."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.cli import _run_query, run_doctor
from src.config import Settings
from src.engine import ResearchEngine, ResearchEvent
from src.server import create_app
from src.storage import ThreadStore


def test_server_health_providers_threads_and_sse(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        llm_provider="local",
        local_model="qwen3.5:4b",
        data_dir=str(tmp_path / "data"),
        outputs_dir=str(tmp_path / "outputs"),
    )
    app = create_app(settings)

    async def fake_check_providers():
        return {
            "default_provider": "local",
            "groq": {"available": False, "default_model": "llama-3.3-70b-versatile", "models": []},
            "local": {
                "available": True,
                "base_url": "http://localhost:11434/v1",
                "default_model": "qwen3.5:4b",
                "models": ["qwen3.5:4b"],
            },
            "search_providers": ["duckduckgo", "wikipedia", "arxiv"],
        }

    async def fake_run(thread_id: str, query: str, **kwargs):
        yield ResearchEvent("stage", {"step": "searching", "detail": "Searching"})
        yield ResearchEvent(
            "sources",
            {
                "sources": [
                    {
                        "idx": 1,
                        "title": "Demo Source",
                        "url": "https://example.com/demo",
                        "domain": "example.com",
                        "snippet": "Demo snippet",
                        "excerpt": "Demo excerpt",
                        "author": None,
                        "published_date": "2026-01-01",
                        "provider": "duckduckgo",
                    }
                ]
            },
        )
        yield ResearchEvent("token", {"text": "Grounded answer [1]."})
        yield ResearchEvent("followups", {"questions": ["Next question?"]})
        yield ResearchEvent("done", {"thread_id": thread_id, "turn_id": "t1"})

    app.state.llm.check_providers = fake_check_providers
    app.state.engine.run = fake_run

    client = TestClient(app)

    assert client.get("/api/health").json()["status"] == "ok"

    prov = client.get("/api/providers").json()
    assert prov["default_provider"] == "local"
    assert prov["local"]["models"] == ["qwen3.5:4b"]

    created = client.post("/api/threads", json={"title": "Test Thread"}).json()
    tid = created["id"]
    assert len(client.get("/api/threads").json()) == 1

    resp = client.post(
        f"/api/threads/{tid}/ask",
        json={"query": "What is Groq?", "mode": "quick", "provider": "local"},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    body = resp.text
    assert "event: sources" in body
    assert "event: token" in body
    assert "Grounded answer [1]." in body
    assert "event: done" in body

    export = client.get(f"/api/threads/{tid}/export")
    assert export.status_code == 200
    assert "Test Thread" in export.text

    assert client.delete(f"/api/threads/{tid}").status_code == 200
    assert client.get(f"/api/threads/{tid}").status_code == 404


async def test_cli_doctor_runs_cleanly(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        llm_provider="auto",
        groq_api_key="",
        local_base_url="http://127.0.0.1:19999/v1",
        data_dir=str(tmp_path / "data"),
        outputs_dir=str(tmp_path / "outputs"),
    )
    report = await run_doctor(settings, quiet=True)
    assert "groq" in report
    assert "local" in report
    assert "search_providers" in report


def test_server_sanitizes_sse_errors_and_allows_127_cors(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        llm_provider="local",
        local_model="qwen3.5:4b",
        port=8765,
        data_dir=str(tmp_path / "data"),
        outputs_dir=str(tmp_path / "outputs"),
    )
    app = create_app(settings)

    async def failing_run(thread_id: str, query: str, **kwargs):
        raise RuntimeError("/Users/secret/internal_key.pem exploded")
        yield  # pragma: no cover

    app.state.engine.run = failing_run
    client = TestClient(app)

    cors_resp = client.options(
        "/api/health",
        headers={
            "Origin": "http://127.0.0.1:8765",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert cors_resp.headers.get("access-control-allow-origin") == "http://127.0.0.1:8765"

    tid = client.post("/api/threads", json={"title": "Err Test"}).json()["id"]
    resp = client.post(
        f"/api/threads/{tid}/ask",
        json={"query": "trigger error", "mode": "quick", "provider": "local"},
    )
    assert resp.status_code == 200
    assert "event: error" in resp.text
    assert "/Users/secret" not in resp.text
    assert "internal_key.pem" not in resp.text


async def test_cli_run_query_deletes_orphan_thread_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    settings = Settings(
        _env_file=None,
        llm_provider="local",
        local_model="qwen3.5:4b",
        data_dir=str(tmp_path / "data"),
        outputs_dir=str(tmp_path / "outputs"),
    )

    async def failing_run(self, thread_id: str, query: str, **kwargs):
        raise RuntimeError("Immediate startup failure")
        yield  # pragma: no cover

    monkeypatch.setattr("src.cli.get_settings", lambda: settings)
    monkeypatch.setattr(ResearchEngine, "run", failing_run)

    rc = await _run_query("failing query", mode="quick", provider="local", model=None)
    assert rc == 1
    store = ThreadStore(settings.db_path)
    assert store.list_threads() == []
