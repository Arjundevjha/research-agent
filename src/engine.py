"""Async Perplexity-style Research Engine supporting Quick Q&A and Deep Research."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from src.config import Settings
from src.extractor import PageExtractor, SourceDocument
from src.llm import LLMClient
from src.search import SearchOrchestrator, SearchResult, canonicalize_url
from src.storage import ThreadStore

logger = logging.getLogger(__name__)

_QUICK_SYSTEM_PROMPT = """You are a sharp, direct research assistant.
Answer the user's question using ONLY the provided numbered sources.

Rules:
- Cite factual claims inline with square brackets matching the source numbers, e.g. [1] or [1][3].
- Never invent a citation number that does not exist in the provided sources.
- Never use AI filler ("In the rapidly evolving landscape...", "It is important to note...").
- Lead with the direct answer in the first 1-2 sentences, then support with crisp paragraphs, bullets, or a compact Markdown table when comparing items.
- If sources disagree or lack specific data, state that plainly."""

_DEEP_SYSTEM_PROMPT = """You are a senior research analyst writing a thorough, publication-grade Markdown report.
Synthesize the provided numbered sources into a clear, structured report.

Rules:
- Cite every factual claim inline with [1], [2], etc. matching the provided source numbers.
- Never fabricate facts, numbers, or citation indices.
- Zero filler phrases, buzzwords, or throat-clearing. Every paragraph must carry concrete evidence.
- Structure:
  # <Clear Report Title>
  ## Executive Summary
  ## <Thematic Section 1..N>
  ## Key Takeaways & Open Questions
  ## References (APA 7th Edition, alphabetical, matching the cited sources)"""


@dataclass
class ResearchEvent:
    """Structured server-sent event emitted by ResearchEngine."""

    event: str
    data: dict[str, Any]


def _slugify(text: str) -> str:
    slug = text.lower().strip()
    slug = re.sub(r"[^\w\s-]", "", slug)
    slug = re.sub(r"[\s_]+", "_", slug)
    slug = re.sub(r"-+", "-", slug)
    return slug[:60] or "research"


def _format_sources_context(sources: list[SourceDocument]) -> str:
    if not sources:
        return "No web sources were retrieved."
    blocks = []
    for s in sources:
        meta_parts = [s.domain]
        if s.author:
            meta_parts.append(f"Author: {s.author}")
        if s.published_date:
            meta_parts.append(f"Date: {s.published_date}")
        header = f"[{s.idx}] {s.title} ({' | '.join(meta_parts)})\nURL: {s.url}"
        blocks.append(f"{header}\nExcerpt: {s.excerpt}")
    return "\n\n".join(blocks)


def _format_history_snippet(turns: list[dict[str, Any]]) -> str:
    if not turns:
        return ""
    recent = turns[-3:]
    lines = []
    for t in recent:
        ans = (t.get("answer") or "")[:400]
        lines.append(f"User: {t.get('query', '')}\nAssistant: {ans}")
    return "\n---\n".join(lines)


class ResearchEngine:
    """Orchestrates query planning, multi-source search, extraction, synthesis, and persistence."""

    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        search: SearchOrchestrator,
        extractor: PageExtractor,
        store: ThreadStore,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.search = search
        self.extractor = extractor
        self.store = store

    async def _plan_queries(
        self,
        query: str,
        history_text: str,
        mode: Literal["quick", "deep"],
        provider: str,
        model: str | None,
    ) -> tuple[list[str], bool]:
        max_q = 4 if mode == "deep" else 3
        prompt = (
            f"Today's date is {datetime.now(UTC).strftime('%Y-%m-%d')}.\n"
            f"Turn the user's question into 1-{max_q} crisp, standalone web search queries.\n"
            f"Also set use_arxiv=true if this is a scientific, technical, or academic topic.\n"
            f'Return strict JSON: {{"queries": ["..."], "use_arxiv": false}}\n'
        )
        if history_text:
            prompt += f"\nPrior conversation context:\n{history_text}\n"
        prompt += f"\nUser question: {query}"

        try:
            plan = await self.llm.complete_json(
                [{"role": "user", "content": prompt}],
                provider=provider,
                model=model if provider == "local" else None,
                tier="fast",
            )
            raw_queries = plan.get("queries", [])
            queries = [str(q).strip() for q in raw_queries if str(q).strip()][:max_q]
            use_arxiv = bool(plan.get("use_arxiv", mode == "deep"))
            if queries:
                return queries, use_arxiv
        except Exception as exc:  # noqa: BLE001
            logger.debug("Query planning fell back to raw query: %s", exc)

        return [query.strip()], mode == "deep"

    async def _plan_gap_queries(
        self,
        query: str,
        sources: list[SourceDocument],
        provider: str,
        model: str | None,
    ) -> list[str]:
        summary = "\n".join(f"- {s.title}: {s.snippet[:160]}" for s in sources[:8])
        prompt = (
            f"Research topic: {query}\n\n"
            f"Sources already found:\n{summary}\n\n"
            "Identify 1-2 specific missing angles, numbers, or recent developments not yet covered. "
            'Return strict JSON: {"gap_queries": ["..."]}'
        )
        try:
            data = await self.llm.complete_json(
                [{"role": "user", "content": prompt}],
                provider=provider,
                model=model if provider == "local" else None,
                tier="fast",
            )
            return [str(q).strip() for q in data.get("gap_queries", []) if str(q).strip()][:2]
        except Exception as exc:  # noqa: BLE001
            logger.debug("Gap analysis skipped: %s", exc)
            return []

    async def _generate_followups(
        self,
        query: str,
        answer: str,
        provider: str,
        model: str | None,
    ) -> list[str]:
        prompt = (
            f"Question: {query}\n\n"
            f"Answer summary: {answer[:1000]}\n\n"
            "Suggest 3 concise, high-value follow-up questions the reader would naturally ask next. "
            'Return strict JSON: {"followups": ["...", "...", "..."]}'
        )
        try:
            data = await self.llm.complete_json(
                [{"role": "user", "content": prompt}],
                provider=provider,
                model=model if provider == "local" else None,
                tier="fast",
            )
            items = [str(q).strip() for q in data.get("followups", []) if str(q).strip()]
            return items[:3]
        except Exception as exc:  # noqa: BLE001
            logger.debug("Follow-up generation skipped: %s", exc)
            return []

    def _save_deep_report(self, topic: str, content: str) -> str:
        self.settings.outputs_path.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        filename = f"{_slugify(topic)}_{ts}.md"
        (self.settings.outputs_path / filename).write_text(content, encoding="utf-8")
        return filename

    async def run(
        self,
        thread_id: str,
        query: str,
        *,
        mode: Literal["quick", "deep"] = "quick",
        provider: str | None = None,
        model: str | None = None,
    ) -> AsyncIterator[ResearchEvent]:
        """Execute a Quick or Deep research turn and yield structured SSE events."""
        t0 = time.monotonic()
        clean_query = query.strip()
        if not clean_query:
            yield ResearchEvent("error", {"message": "Query cannot be empty."})
            return

        thread = self.store.get_thread(thread_id)
        if thread is None:
            yield ResearchEvent("error", {"message": f"Thread '{thread_id}' not found."})
            return

        if not thread["turns"] and thread["title"] in ("New Research", "Initial", ""):
            self.store.update_thread_title(thread_id, clean_query[:90])

        history_text = _format_history_snippet(thread["turns"])
        resolved_provider = await self.llm.resolve_provider(provider)
        resolved_model = await self.llm.resolve_model(
            resolved_provider, model, tier="smart"
        )

        # 1. Query Planning
        yield ResearchEvent(
            "stage",
            {"step": "planning", "detail": "Planning search queries"},
        )
        queries, use_arxiv = await self._plan_queries(
            clean_query, history_text, mode, resolved_provider, resolved_model
        )
        yield ResearchEvent("queries", {"queries": queries})

        # 2. Search
        yield ResearchEvent(
            "stage",
            {
                "step": "searching",
                "detail": f"Searching across {len(queries)} {'query' if len(queries) == 1 else 'queries'}",
            },
        )
        max_results = 10 if mode == "deep" else 7
        raw_results: list[SearchResult] = await self.search.search(
            queries, include_arxiv=use_arxiv, max_results=max_results
        )

        # 3. Extraction
        char_budget = 2200 if mode == "deep" else 1200
        max_pages = 8 if mode == "deep" else 5
        yield ResearchEvent(
            "stage",
            {"step": "reading", "detail": f"Reading {min(len(raw_results), max_pages)} sources"},
        )
        sources = await self.extractor.extract_all(
            raw_results, max_pages=max_pages, max_chars=char_budget
        )

        # 4. Deep mode Round 2 gap analysis
        if mode == "deep" and sources:
            yield ResearchEvent(
                "stage",
                {"step": "analyzing_gaps", "detail": "Checking for evidence gaps"},
            )
            gap_queries = await self._plan_gap_queries(
                clean_query, sources, resolved_provider, resolved_model
            )
            if gap_queries:
                yield ResearchEvent("queries", {"queries": queries + gap_queries})
                extra_raw = await self.search.search(
                    gap_queries, include_arxiv=True, max_results=5
                )
                existing_urls = {canonicalize_url(s.url) for s in sources}
                new_raw = [
                    r for r in extra_raw if canonicalize_url(r.url) not in existing_urls
                ]
                if new_raw:
                    extra_docs = await self.extractor.extract_all(
                        new_raw, max_pages=4, max_chars=char_budget
                    )
                    for doc in extra_docs:
                        doc.idx = len(sources) + 1
                        sources.append(doc)

        yield ResearchEvent("sources", {"sources": [s.to_dict() for s in sources]})

        # 5. Grounded Streaming Synthesis
        yield ResearchEvent("stage", {"step": "writing", "detail": "Synthesizing answer"})
        sources_context = _format_sources_context(sources)
        system_prompt = _DEEP_SYSTEM_PROMPT if mode == "deep" else _QUICK_SYSTEM_PROMPT

        user_parts = []
        if history_text:
            user_parts.append(f"Prior conversation:\n{history_text}")
        user_parts.append(f"Retrieved sources:\n{sources_context}")
        user_parts.append(f"Current question: {clean_query}")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

        answer_chunks: list[str] = []
        stream_metrics: dict[str, Any] = {}
        async for token in self.llm.stream(
            messages,
            provider=resolved_provider,
            model=resolved_model,
            tier="smart",
            temperature=0.2,
            max_tokens=3600 if mode == "deep" else 1600,
            metrics_out=stream_metrics,
        ):
            answer_chunks.append(token)
            yield ResearchEvent("token", {"text": token})

        full_answer = "".join(answer_chunks).strip()

        # 6. Follow-up questions
        followups = await self._generate_followups(
            clean_query, full_answer, resolved_provider, resolved_model
        )
        yield ResearchEvent("followups", {"questions": followups})

        # 7. Persist turn & optional Deep Research report
        report_filename: str | None = None
        if mode == "deep" and full_answer:
            report_filename = self._save_deep_report(clean_query, full_answer)

        total_ms = int((time.monotonic() - t0) * 1000)
        metrics = {
            "provider": stream_metrics.get("provider", resolved_provider),
            "model": stream_metrics.get("model", resolved_model),
            "prompt_tokens": stream_metrics.get("prompt_tokens", 0),
            "completion_tokens": stream_metrics.get("completion_tokens", 0),
            "tokens_per_second": stream_metrics.get("tokens_per_second", 0.0),
            "duration_ms": total_ms,
            "source_count": len(sources),
        }
        yield ResearchEvent("metrics", metrics)

        turn = self.store.add_turn(
            thread_id=thread_id,
            query=clean_query,
            mode=mode,
            provider=metrics["provider"],
            model=metrics["model"],
            answer=full_answer,
            sources=sources,
            followups=followups,
            metrics=metrics,
            report_filename=report_filename,
        )

        yield ResearchEvent(
            "done",
            {
                "thread_id": thread_id,
                "turn_id": turn["id"],
                "report_filename": report_filename,
            },
        )
