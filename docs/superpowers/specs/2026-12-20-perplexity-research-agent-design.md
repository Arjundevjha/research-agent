# Research Agent v2 — Perplexity-Grade Groq + Local AI Research Engine

**Date:** 2026-12-20  
**Repository:** `/Users/abc/Desktop/Projects/Agents/research-agent`  
**Status:** Proposed (Awaiting Approval)

---

## 1. Intent & Why

Transform `research-agent` from a slow, Gemini-only CrewAI script with a generic template UI into a fast, daily-driver **Perplexity replacement**:

- **Fast interactive Q&A first:** Ask a question, see live search & reading progress, get a streaming grounded answer in seconds with clickable `[1]` citations, source cards, and multi-turn follow-up threads.
- **Deep Research on demand:** Flip a toggle when you need a thorough, multi-round cited report with APA 7th Edition references.
- **Zero Gemini, Groq + Local AI first:** Remove all Gemini/OpenRouter dependencies. Support **Groq** (cloud speed with strict TPM/RPM rate-limit governance) and **Local AI** (Ollama auto-discovery + any OpenAI-compatible local server such as LM Studio, `llama.cpp`, or vLLM), switchable live from the UI or CLI.
- **De-slopped craft:** Replace the glassmorphic emoji-heavy frontend and fragile regex markdown parser with a restrained, editorial research workbench built for real daily use.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Quick Search mode (default, ~3–8s):** Query planning → parallel web/academic search → parallel clean article extraction → token-by-token SSE streaming answer with clickable `[n]` citations, source cards, and 3 contextual follow-up questions.
- **Deep Research mode (toggle, ~30–90s):** Multi-question decomposition → Round 1 search/read → gap analysis → Round 2 targeted follow-up searches → structured long-form Markdown report with inline citations and APA 7th Ed References (saved to `outputs/`).
- **Persistent follow-up threads:** SQLite-backed conversation history where follow-ups retain prior Q&A and source context.
- **Groq + Local AI parity:** Unified async LLM client with Groq TPM/RPM/TPS governance (`x-ratelimit-*` headers, rolling 60s TPM window, HTTP 429 `Retry-After` backoff, tok/s telemetry) and live Ollama / OpenAI-compatible local model discovery.
- **100% free built-in search + optional API upgrades:** DuckDuckGo + Wikipedia + arXiv out of the box (zero API keys required), plus automatic opt-in for SearXNG, Tavily, or Brave when configured in `.env`.
- **First-class CLI & diagnostics:** `./run` and `./agent` wrappers (`ask`, `deep`, `serve`, `doctor`) matching sibling `file-organizer-agent`.
- **Verified quality:** Comprehensive `pytest` suite, clean `ruff` lint, clean `tsc`/`vite build`, and live UI verification.

### Non-Goals
- Multi-user authentication, accounts, or cloud deployment hosting.
- Headless browser (Playwright/Selenium) scraping in the live search hot path.
- Preserving CrewAI or Gemini/OpenRouter compatibility.

### Anti-Goals (Failure Conditions)
- **AI-slop UI:** Glassmorphism cards, emoji status lines, eyebrow kickers, regex markdown parsing, or unclickable decorative citation badges.
- **Groq rate-limit crashes:** Unthrottled parallel LLM calls or bloated raw HTML dumps that blow past Groq's free-tier TPM limits.
- **Hallucinated citations:** Citing `[n]` indices that don't exist in the retrieved source list or fabricating URLs/authors.
- **Gemini/OpenRouter leftovers:** Any remaining `google-genai`, `GEMINI_API_KEY`, or `OPENROUTER_API_KEY` references in code, dependencies, or `.env.example`.

---

## 3. Approaches Considered

| Approach | Summary | Tradeoff | Decision |
| :--- | :--- | :--- | :--- |
| **A. Purpose-Built Async Engine + Streaming UI** | Drop CrewAI; build async FastAPI + SSE engine (`groq`/`openai` SDKs, parallel search + `trafilatura` extraction, SQLite threads) and de-slopped React/TS UI. | Full rewrite of `src/` and `frontend/src/`, in exchange for 5–10× faster answers, real token streaming, tight Groq TPM control, and zero framework bloat. | **Picked** |
| **B. Hybrid (Async Quick + CrewAI Deep)** | Async engine for Quick Q&A, keep CrewAI (via LiteLLM) for Deep Research. | Maintains two LLM/tool stacks, keeps heavy dependencies, and Deep Research still can't stream or share the Groq governor cleanly. | Rejected |
| **C. Minimal CrewAI Patch** | Swap Gemini → Groq/Ollama in `src/config.py` and restyle `App.tsx`. | Smallest diff, but cannot deliver fast interactive Q&A, token streaming, or conversational follow-ups. | Rejected |

**Search Source Choice (Picked):** 100% free built-in (DuckDuckGo + Wikipedia + arXiv) + optional Tavily / Brave / SearXNG automatically activated when configured in `.env`.

---

## 4. System Architecture

### 4.1 Backend Modules (`src/`)

```
src/
├── __init__.py
├── config.py        # Pydantic Settings (.env) — Groq, Local AI, Search, Paths
├── rate_limiter.py  # Async Groq TPM/RPM/TPS governor + 429 Retry-After backoff
├── llm.py           # Unified async LLMClient (Groq + Ollama/OpenAI-compatible)
├── search.py        # Pluggable async search (DDG, Wikipedia, arXiv + optional Tavily/Brave/SearXNG)
├── extractor.py     # Concurrent async page fetcher (SSRF-guarded) + trafilatura/BS4 extraction
├── engine.py        # Quick & Deep research orchestrator yielding structured SSE events
├── storage.py       # SQLite persistence (threads, turns, sources, citations)
├── server.py        # FastAPI app (REST + SSE streaming + static frontend)
└── cli.py           # Rich CLI (ask, deep, serve, doctor)
```

Plus root wrappers: `main.py` (delegates to `src.cli`), `./run`, `./agent`, `.env.example`, and `tests/`.

### 4.2 Configuration & Providers (`src/config.py`, `src/llm.py`, `src/rate_limiter.py`)
- **Zero Gemini:** Remove `crewai[google-genai]` and `crewai-tools` from `pyproject.toml`. Add `groq`, `openai`, `httpx`, `trafilatura`, `pydantic-settings`, `rich`, `ddgs` (or `duckduckgo-search`), and dev deps `pytest`, `pytest-asyncio`, `ruff`.
- **Groq Provider:**
  - `GROQ_API_KEY`
  - `GROQ_FAST_MODEL` (default: `llama-3.1-8b-instant` or `openai/gpt-oss-20b` for fast query planning & follow-ups)
  - `GROQ_SMART_MODEL` (default: `llama-3.3-70b-versatile` for grounded synthesis & Deep Research)
  - `GROQ_MAX_TPM` (default: `12000`), `GROQ_MIN_DELAY_SEC` (default: `0.25`)
  - Async `GroqRateLimiter` parses `x-ratelimit-remaining-tokens` / `x-ratelimit-reset-tokens`, enforces a 60s rolling TPM window, retries HTTP 429 with `Retry-After` exponential backoff, and tracks `tokens_per_second`.
- **Local AI Provider:**
  - `LOCAL_BASE_URL` (default: `http://localhost:11434/v1` — works out of the box with Ollama, or point to LM Studio `http://localhost:1234/v1` / `llama.cpp` / vLLM)
  - `LOCAL_API_KEY` (default: `ollama`)
  - `LOCAL_MODEL` (default: auto-select first installed Ollama model, e.g., `qwen3.5:4b`, if unset)
  - `list_local_models()` queries Ollama's `/api/tags` (with fallback to OpenAI `/v1/models`) so the UI dropdown always reflects live locally installed models.
  - Cleanly strips `<think>...</think>` blocks from reasoning models (`qwen3.5`, `deepseek-r1`, etc.) so answers stay crisp while still supporting streaming.
- **Provider Resolution (`LLM_PROVIDER`):** `groq`, `local`, or `auto` (uses Groq if `GROQ_API_KEY` is set, otherwise falls back to Local AI). Users can override provider and model per-request in both UI and CLI.

### 4.3 Search & Extraction (`src/search.py`, `src/extractor.py`)
- **Free Built-in Search:**
  - **DuckDuckGo** (general web, news)
  - **Wikipedia** (canonical definitions, overviews, dates via REST API)
  - **arXiv** (scientific/technical papers via Atom API — engaged automatically when query planner flags academic/technical intent or in Deep mode)
- **Optional Configured Search:** If `SEARXNG_URL`, `TAVILY_API_KEY`, or `BRAVE_API_KEY` is set in `.env`, they are automatically added to the search pool.
- **Deduplication & Ranking:** Canonicalize URLs (strip tracking params like `utm_*`), deduplicate across queries/providers, diversify domains (avoid 5 results from the same host).
- **Safe Concurrent Extraction (`extractor.py`):**
  - Fetch top candidate URLs concurrently via `httpx.AsyncClient` (`timeout=10s`, max body 2 MB).
  - SSRF guard: allow only `http`/`https` schemes and reject localhost/private/link-local IP ranges.
  - Extract clean article text + metadata (title, author, published date) via `trafilatura`, falling back to BeautifulSoup and search snippets if a site blocks scraping.
  - Strict per-source excerpt budget (`~1,200` chars in Quick mode, `~2,500` chars in Deep mode) so total synthesis prompt stays lean and fast on both Groq free tier and 4B–8B local models.

### 4.4 Research Engine (`src/engine.py`)
Emits typed `ResearchEvent` objects over SSE:
- `stage`: `{ step: "planning" | "searching" | "reading" | "analyzing_gaps" | "writing", detail: string }`
- `queries`: `{ queries: string[] }`
- `sources`: `{ sources: SourceItem[] }` (1-indexed `[1]..[N]` with title, url, domain, snippet, author, date, provider)
- `token`: `{ text: string }` (streamed answer chunks)
- `followups`: `{ questions: string[] }` (3 crisp follow-up questions)
- `metrics`: `{ provider, model, duration_ms, prompt_tokens, completion_tokens, tokens_per_second, source_count }`
- `done`: `{ thread_id, turn_id, report_filename?: string }`
- `error`: `{ message: string }`

**Quick Mode Flow:**
1. Context-aware query planning (incorporates last 3 turns of thread history to resolve pronouns/follow-ups into 1–3 standalone search queries + decides if arXiv/Wikipedia should be queried).
2. Parallel search across active providers → dedup & select top 6–8 results.
3. Parallel extraction of top 5 pages (graceful fallback to snippets on timeout/403).
4. Stream grounded synthesis using strict citation rules: inline `[1]`, `[2]` strictly matching retrieved source indices; direct, jargon-free prose.
5. Generate 3 concise follow-up questions; persist turn + sources to SQLite.

**Deep Research Mode Flow:**
1. Plan 3–5 focused sub-questions.
2. Round 1 parallel search & extraction (8–12 sources).
3. Gap analysis: inspect collected evidence for unanswered sub-questions or missing data; generate 1–2 targeted Round 2 searches if needed.
4. Stream structured long-form Markdown report (Executive Summary, thematic sections, Conclusion, APA 7th Ed References) with inline `[n]` citations.
5. Save report to `outputs/<slug>_<timestamp>.md` AND persist turn in SQLite.

### 4.5 Persistence (`src/storage.py`)
SQLite database at `data/research.db` (ignored in `.gitignore`):
- `threads(id, title, created_at, updated_at)`
- `turns(id, thread_id, query, mode, provider, model, answer, followups_json, metrics_json, report_filename, created_at)`
- `sources(id, turn_id, idx, title, url, domain, snippet, excerpt, author, published_date, provider)`

### 4.6 API Endpoints (`src/server.py`)
- `GET /api/health` — liveness check
- `GET /api/providers` — Groq key status + curated Groq models, live discovered local models (`LOCAL_BASE_URL`), active search providers, defaults
- `GET /api/threads` — list threads ordered by `updated_at DESC` (with optional `?q=` search filter)
- `POST /api/threads` — create empty thread (or auto-created on first ask)
- `GET /api/threads/{thread_id}` — full thread with turns and sources
- `DELETE /api/threads/{thread_id}` — delete thread and cascade turns/sources
- `POST /api/threads/{thread_id}/ask` — SSE `StreamingResponse` for a new turn (`{ query, mode, provider, model }`)
- `GET /api/threads/{thread_id}/export` — download thread as clean Markdown with APA references

### 4.7 De-Slopped Frontend (`frontend/src/`)
- **Dependencies:** Add `react-markdown`, `remark-gfm` (replacing the fragile regex parser). Keep `lucide-react`.
- **Visual Direction:** Clean editorial research workbench (Perplexity / Linear / IA Writer restraint).
  - Light/dark theme toggle with calibrated neutral surfaces, `1px` hairline borders, high contrast (≥4.5:1), ~68–72ch reading measure, and tabular numerals for latency/tok/s metrics.
  - Zero `glass-card`, zero glowing orbs, zero emoji status lines, zero eyebrow kickers, zero `Antigravity v1.0.0` boilerplate.
- **Core Interactions:**
  - **Left Rail (collapsible):** New Thread button, thread search filter, recent thread list with delete, compact provider connection pill.
  - **Composer (Home & Sticky Follow-up):** Auto-growing textarea (`Enter` to send, `Shift+Enter` for newline), `Quick` / `Deep` segmented mode switch, live `Groq` / `Local` provider & model selector, Stop button during streaming.
  - **Answer Canvas:**
    - Compact live status step indicator while researching (shows exact queries being searched & sources read; collapses cleanly once streaming completes).
    - Horizontal Source Cards row (`[1] domain · title`) — clicking a card opens a clean slide-over Source Inspector showing the extracted excerpt, metadata, and external link.
    - Streamed Markdown answer with interactive inline `[1]` citation pills (hover shows source title/domain, click opens/highlights that source).
    - Compact metadata bar (`groq · llama-3.3-70b-versatile · 138 tok/s · 6 sources`), Copy Answer, Export Markdown/APA.
    - 3 clickable Follow-Up chips that immediately continue the thread.

---

## 5. Builder Calls & Verification Plan

### Defaults I'm Proposing (Tell Me If You Want Changes)
- **Default Groq models:** `llama-3.1-8b-instant` (fast planning/follow-ups) + `llama-3.3-70b-versatile` (synthesis/deep reports), both overridable via `.env` or UI dropdown.
- **Default Local AI:** Ollama at `http://localhost:11434/v1` with auto-discovery (will immediately pick up your installed `qwen3.5:4b`).
- **Git hygiene:** Work on a feature branch (e.g., `feat/groq-local-perplexity-engine`), add `graphify-out/` and `data/` to `.gitignore`, commit cleanly per milestone, open a PR when done.

### Verification Plan
1. `uv run pytest -v` — full unit & integration suite covering config, rate limiter, LLM client (Groq + Ollama + `<think>` stripping), search, extractor (including SSRF guard), SQLite storage, Quick & Deep engine SSE streams, and FastAPI endpoints.
2. `uv run ruff check src tests` — zero lint errors.
3. `cd frontend && npm run build && npm run lint` — clean TypeScript + Vite production build.
4. `./run doctor` — live diagnostic check of Groq + Ollama (`qwen3.5:4b`) + search providers.
5. Live server + browser verification (screenshots & interactive Q&A check) + Snyk code scan.
