# Handoff: `research-agent` (v2)

## Executive Summary
Rebuilt `research-agent` on branch `feat/groq-local-perplexity-engine` from a Gemini-only CrewAI script into a fast, Perplexity-style streaming research workbench and CLI powered by **Groq** and **Local AI** (Ollama / OpenAI-compatible servers), with a de-slopped React + TypeScript frontend.

## Active Codebase State
- `src/config.py` — Pydantic `Settings` (`LLM_PROVIDER=auto|groq|local`, Groq models & TPM limits, Local AI base URL/model, optional Tavily/Brave/SearXNG). Legacy `LLM_PROVIDER=google` normalizes safely to `auto`.
- `src/rate_limiter.py` — Async `GroqRateLimiter` tracking rolling 60s TPM, min pacing delay, `x-ratelimit-*` headers, and `TokenStats.tokens_per_second`.
- `src/llm.py` — Unified async `LLMClient` (`groq.AsyncGroq` + `openai.AsyncOpenAI`), live Ollama `/api/tags` + `/v1/models` auto-discovery, HTTP 429 `Retry-After` backoff, and streaming `ThinkTagFilter` for reasoning models (`qwen3.5:4b`).
- `src/search.py` — Pluggable async search (DuckDuckGo, Wikipedia, arXiv + optional Tavily/Brave/SearXNG) with URL canonicalization, deduplication, and per-domain caps.
- `src/extractor.py` — Concurrent `httpx` fetcher with SSRF/private-IP guard (`is_safe_url`) and `trafilatura` + BeautifulSoup extraction with snippet fallback.
- `src/storage.py` — SQLite (`data/research.db`) persistence for threads, turns, sources, and APA 7th Edition Markdown export.
- `src/engine.py` — Async `ResearchEngine` emitting SSE events (`stage`, `queries`, `sources`, `token`, `followups`, `metrics`, `done`, `error`) for both **Quick Search** and **Deep Research** (multi-round gap analysis + `outputs/*.md`).
- `src/server.py` — FastAPI REST + SSE API (`/api/health`, `/api/providers`, `/api/threads`, `/api/threads/{id}/ask`, `/api/threads/{id}/export`) serving `frontend/dist`.
- `src/cli.py`, `main.py`, `./run`, `./agent` — Rich CLI (`ask`, `deep`, `serve`, `doctor`).
- `frontend/src/` — De-slopped editorial React + TS workbench (`react-markdown`, `remark-gfm`, clickable `[n]` citation pills, slide-over `SourceDrawer`, live Groq/Local model picker, Quick/Deep toggle, light/dark theme).
- `tests/` — 43 unit/integration tests (`uv run pytest -v`, `uv run ruff check src tests main.py`).

## Key Technical Decisions
- Replaced `crewai[google-genai]` with a lean async engine to enable real SSE token streaming, sub-10s Quick Search, multi-turn follow-up threads, and tight Groq TPM control.
- Removed all Gemini and OpenRouter code/dependencies.

## Immediate Next Steps
1. Add `GROQ_API_KEY` to `.env` (or use Ollama locally with `qwen3.5:4b`).
2. Run `./run doctor` to confirm providers, then `./run serve` to open the web workbench at `http://127.0.0.1:8000`.
