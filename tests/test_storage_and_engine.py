"""Tests for SQLite ThreadStore and Quick/Deep async ResearchEngine."""

from pathlib import Path
from unittest.mock import AsyncMock

from src.config import Settings
from src.engine import ResearchEngine
from src.extractor import PageExtractor, SourceDocument
from src.llm import LLMClient, LLMResponse
from src.search import SearchOrchestrator, SearchResult
from src.storage import ThreadStore


def test_thread_store_crud_and_export(tmp_path: Path):
    store = ThreadStore(tmp_path / "research.db")
    thread = store.create_thread("Solid state batteries")
    tid = thread["id"]

    sources = [
        SourceDocument(
            idx=1,
            title="Solid-State Battery Advances",
            url="https://example.com/ssb",
            domain="example.com",
            snippet="500 Wh/kg cells tested.",
            excerpt="Full excerpt about 500 Wh/kg cells.",
            author="Jane Smith",
            published_date="2026-04-12",
            provider="duckduckgo",
        )
    ]

    turn = store.add_turn(
        thread_id=tid,
        query="What is the energy density of solid-state batteries?",
        mode="quick",
        provider="groq",
        model="llama-3.3-70b-versatile",
        answer="Current prototypes reach 500 Wh/kg [1].",
        sources=sources,
        followups=["How fast do they charge?"],
        metrics={"tokens_per_second": 140.2, "duration_ms": 1200},
    )
    assert turn["id"]
    assert len(store.list_threads()) == 1
    assert len(store.list_threads(query="solid")) == 1
    assert len(store.list_threads(query="nonexistent")) == 0

    fetched = store.get_thread(tid)
    assert fetched is not None
    assert len(fetched["turns"]) == 1
    assert fetched["turns"][0]["sources"][0]["idx"] == 1
    assert fetched["turns"][0]["followups"] == ["How fast do they charge?"]

    md = store.export_markdown(tid)
    assert md is not None
    assert "Solid state batteries" in md
    assert "Smith" in md or "Jane Smith" in md
    assert "https://example.com/ssb" in md

    assert store.delete_thread(tid) is True
    assert store.get_thread(tid) is None


async def test_engine_quick_mode_streams_events_and_followups(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        llm_provider="local",
        local_model="qwen3.5:4b",
        data_dir=str(tmp_path / "data"),
        outputs_dir=str(tmp_path / "outputs"),
    )
    store = ThreadStore(settings.db_path)
    thread = store.create_thread("Initial")

    llm = LLMClient(settings)
    llm.complete_json = AsyncMock(  # type: ignore[method-assign]
        side_effect=[
            {"queries": ["solid state battery 2026"], "use_arxiv": False},
            {"followups": ["Who leads production?", "What is the cost per kWh?", "Cycle life?"]},
        ]
    )

    async def fake_stream(messages, **kwargs):
        metrics = {
            "provider": "local",
            "model": "qwen3.5:4b",
            "prompt_tokens": 120,
            "completion_tokens": 24,
            "duration_ms": 500,
            "tokens_per_second": 48.0,
        }
        if kwargs.get("metrics_out") is not None:
            kwargs["metrics_out"].update(metrics)
        llm.last_metrics = metrics
        yield "Solid-state cells hit "
        yield "500 Wh/kg [1]."

    llm.stream = fake_stream  # type: ignore[method-assign]

    search = SearchOrchestrator(settings)
    search.search = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            SearchResult(
                title="SSB 2026 Review",
                url="https://battery.example.com/2026",
                domain="battery.example.com",
                snippet="500 Wh/kg milestone.",
                provider="duckduckgo",
            )
        ]
    )

    extractor = PageExtractor()
    extractor.extract_all = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            SourceDocument(
                idx=1,
                title="SSB 2026 Review",
                url="https://battery.example.com/2026",
                domain="battery.example.com",
                snippet="500 Wh/kg milestone.",
                excerpt="New solid-state cells hit 500 Wh/kg in 2026 trials.",
                provider="duckduckgo",
            )
        ]
    )

    engine = ResearchEngine(settings, llm, search, extractor, store)
    events = [
        ev
        async for ev in engine.run(
            thread["id"],
            "What is the latest solid state battery energy density?",
            mode="quick",
            provider="local",
            model="qwen3.5:4b",
        )
    ]

    names = [e.event for e in events]
    assert "stage" in names
    assert "queries" in names
    assert "sources" in names
    assert "token" in names
    assert "followups" in names
    assert "metrics" in names
    assert names[-1] == "done"

    answer_text = "".join(e.data["text"] for e in events if e.event == "token")
    assert answer_text == "Solid-state cells hit 500 Wh/kg [1]."

    saved = store.get_thread(thread["id"])
    assert saved is not None
    assert len(saved["turns"]) == 1
    assert saved["turns"][0]["answer"] == "Solid-state cells hit 500 Wh/kg [1]."
    assert len(saved["turns"][0]["followups"]) == 3


async def test_engine_deep_mode_runs_gap_analysis_and_saves_report(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        llm_provider="local",
        local_model="qwen3.5:4b",
        data_dir=str(tmp_path / "data"),
        outputs_dir=str(tmp_path / "outputs"),
    )
    store = ThreadStore(settings.db_path)
    thread = store.create_thread("Fusion 2026")

    llm = LLMClient(settings)
    llm.complete_json = AsyncMock(  # type: ignore[method-assign]
        side_effect=[
            {"queries": ["tokamak Q>1 2026", "laser fusion milestones 2026"], "use_arxiv": True},
            {"gap_queries": ["ITER timeline 2026"]},
            {"followups": ["What is ITER's first plasma date?"]},
        ]
    )

    async def fake_stream(messages, **kwargs):
        metrics = {
            "provider": "local",
            "model": "qwen3.5:4b",
            "prompt_tokens": 300,
            "completion_tokens": 80,
            "duration_ms": 1000,
            "tokens_per_second": 80.0,
        }
        if kwargs.get("metrics_out") is not None:
            kwargs["metrics_out"].update(metrics)
        llm.last_metrics = metrics
        yield "# Fusion Energy 2026\n\nNet gain achieved [1]."

    llm.stream = fake_stream  # type: ignore[method-assign]
    llm.complete = AsyncMock(  # type: ignore[method-assign]
        return_value=LLMResponse(content="ok", provider="local", model="qwen3.5:4b")
    )

    search = SearchOrchestrator(settings)
    search.search = AsyncMock(  # type: ignore[method-assign]
        side_effect=[
            [
                SearchResult(
                    title="Tokamak Update",
                    url="https://fusion.example.com/1",
                    domain="fusion.example.com",
                    snippet="Q>1 achieved.",
                    provider="duckduckgo",
                )
            ],
            [
                SearchResult(
                    title="ITER Schedule",
                    url="https://iter.example.com/schedule",
                    domain="iter.example.com",
                    snippet="Updated schedule.",
                    provider="duckduckgo",
                )
            ],
        ]
    )

    extractor = PageExtractor()
    extractor.extract_all = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            SourceDocument(
                idx=1,
                title="Tokamak Update",
                url="https://fusion.example.com/1",
                domain="fusion.example.com",
                snippet="Q>1 achieved.",
                excerpt="Q>1 achieved in 2026.",
                provider="duckduckgo",
            ),
            SourceDocument(
                idx=2,
                title="ITER Schedule",
                url="https://iter.example.com/schedule",
                domain="iter.example.com",
                snippet="Updated schedule.",
                excerpt="Updated ITER timeline.",
                provider="duckduckgo",
            ),
        ]
    )

    engine = ResearchEngine(settings, llm, search, extractor, store)
    events = [
        ev
        async for ev in engine.run(
            thread["id"],
            "Fusion energy milestones 2026",
            mode="deep",
            provider="local",
        )
    ]

    done_ev = next(e for e in events if e.event == "done")
    report_filename = done_ev.data.get("report_filename")
    assert report_filename is not None
    report_path = settings.outputs_path / report_filename
    assert report_path.exists()
    assert "Fusion Energy 2026" in report_path.read_text(encoding="utf-8")


async def test_engine_handles_empty_search_gracefully(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        llm_provider="local",
        local_model="qwen3.5:4b",
        data_dir=str(tmp_path / "data"),
        outputs_dir=str(tmp_path / "outputs"),
    )
    store = ThreadStore(settings.db_path)
    thread = store.create_thread("Empty")

    llm = LLMClient(settings)
    llm.complete_json = AsyncMock(return_value={"queries": ["obscure query"], "use_arxiv": False})  # type: ignore[method-assign]

    async def fake_stream(messages, **kwargs):
        metrics = {
            "provider": "local",
            "model": "qwen3.5:4b",
            "prompt_tokens": 50,
            "completion_tokens": 15,
            "duration_ms": 200,
            "tokens_per_second": 75.0,
        }
        if kwargs.get("metrics_out") is not None:
            kwargs["metrics_out"].update(metrics)
        llm.last_metrics = metrics
        yield "No live web sources were returned for this query."

    llm.stream = fake_stream  # type: ignore[method-assign]

    search = SearchOrchestrator(settings)
    search.search = AsyncMock(return_value=[])  # type: ignore[method-assign]

    extractor = PageExtractor()
    engine = ResearchEngine(settings, llm, search, extractor, store)
    events = [ev async for ev in engine.run(thread["id"], "obscure query", mode="quick")]
    assert events[-1].event == "done"
    sources_events = [e for e in events if e.event == "sources"]
    assert sources_events[0].data["sources"] == []


def test_thread_store_enables_wal_and_busy_timeout(tmp_path: Path):
    store = ThreadStore(tmp_path / "wal.db")
    with store._connect() as conn:
        journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        busy_timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert str(journal_mode).lower() == "wal"
    assert int(busy_timeout) == 5000


async def test_engine_reading_stage_uses_max_pages(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        llm_provider="local",
        local_model="qwen3.5:4b",
        data_dir=str(tmp_path / "data"),
        outputs_dir=str(tmp_path / "outputs"),
    )
    store = ThreadStore(settings.db_path)
    thread = store.create_thread("Counts")

    llm = LLMClient(settings)
    llm.complete_json = AsyncMock(  # type: ignore[method-assign]
        return_value={"queries": ["q"], "use_arxiv": False, "followups": [], "gap_queries": []}
    )

    async def fake_stream(messages, **kwargs):
        if kwargs.get("metrics_out") is not None:
            kwargs["metrics_out"].update({"provider": "local", "model": "qwen3.5:4b"})
        yield "Answer."

    llm.stream = fake_stream  # type: ignore[method-assign]

    raw_10 = [
        SearchResult(
            title=f"Item {i}",
            url=f"https://example.com/{i}",
            domain="example.com",
            snippet="snip",
            provider="duckduckgo",
        )
        for i in range(10)
    ]
    search = SearchOrchestrator(settings)
    search.search = AsyncMock(return_value=raw_10)  # type: ignore[method-assign]
    extractor = PageExtractor()
    extractor.extract_all = AsyncMock(return_value=[])  # type: ignore[method-assign]

    engine = ResearchEngine(settings, llm, search, extractor, store)

    quick_events = [ev async for ev in engine.run(thread["id"], "quick test", mode="quick")]
    quick_reading = next(
        e for e in quick_events if e.event == "stage" and e.data.get("step") == "reading"
    )
    assert quick_reading.data["detail"] == "Reading 5 sources"

    deep_events = [ev async for ev in engine.run(thread["id"], "deep test", mode="deep")]
    deep_reading = next(
        e for e in deep_events if e.event == "stage" and e.data.get("step") == "reading"
    )
    assert deep_reading.data["detail"] == "Reading 8 sources"
