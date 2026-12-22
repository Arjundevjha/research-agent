# Research Agent v2 (Perplexity-Grade Groq + Local AI) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild `research-agent` into a fast, Perplexity-grade interactive research workbench and CLI powered by Groq and Local AI (Ollama / OpenAI-compatible servers), removing Gemini and CrewAI completely.

**Architecture:** A modular async Python backend (`src/`) with a unified Groq + Local LLM client, Groq TPM/RPM rate-limit governor, free multi-source search (DuckDuckGo + Wikipedia + arXiv + optional Tavily/Brave/SearXNG), SSRF-guarded `trafilatura` extraction, SQLite thread persistence, and FastAPI SSE streaming — paired with a de-slopped editorial React + TypeScript frontend (`frontend/src/`) and Rich CLI (`./run`, `./agent`).

**Tech Stack:** Python 3.13 (`uv`), FastAPI, Uvicorn, `groq`, `openai`, `httpx`, `trafilatura`, `beautifulsoup4`, `ddgs` / `duckduckgo-search`, `pydantic-settings`, `rich`, `sqlite3`, `pytest`, `pytest-asyncio`, `ruff`; React 19, TypeScript, Vite, `react-markdown`, `remark-gfm`, `lucide-react`.

**Spec:** [2026-12-20-perplexity-research-agent-design.md](file:///Users/abc/Desktop/Projects/Agents/research-agent/docs/superpowers/specs/2026-12-20-perplexity-research-agent-design.md)

## Global Constraints

- Zero Gemini or OpenRouter references anywhere in dependencies, code, `.env.example`, or docs.
- Never commit `graphify-out/`, `data/`, `.env`, or generated `outputs/`.
- Work on feature branch `feat/groq-local-perplexity-engine` (never push directly to `main`); commit cleanly per task milestone.
- Groq free-tier safety: cap extracted source excerpts (`~1,200` chars Quick / `~2,500` chars Deep) and enforce `GroqRateLimiter` (`GROQ_MAX_TPM=12000`, `GROQ_MIN_DELAY_SEC=0.25`, HTTP 429 `Retry-After` backoff).
- Local AI: default `LOCAL_BASE_URL=http://localhost:11434/v1` with live Ollama model discovery (`/api/tags` + `/v1/models` fallback) and `<think>...</think>` stripping for reasoning models (`qwen3.5:4b`).
- UI craft: zero `glass-card`, zero emoji status lines, zero eyebrow kickers, zero regex markdown parsing, ≥4.5:1 contrast, interactive `[n]` citation pills, light/dark toggle.

## Review Focus

1. **SSRF / Private IP blocking in extractor:** Malicious or local URLs (`http://127.0.0.1`, `http://169.254.169.254`, `file:///etc/passwd`) must be rejected before making outbound HTTP requests (pinned in Task 3).
2. **Reasoning model `<think>` tags during streaming:** Local models like `qwen3.5:4b` emit `<think>...</think>` blocks across chunk boundaries; streaming parser must suppress thinking tags cleanly without leaking partial `<thi` tokens or dropping answer text (pinned in Task 2).
3. **Graceful fallback when Ollama is offline or Groq key is missing:** `/api/providers` and `./run doctor` must report availability cleanly without crashing, and `LLM_PROVIDER=auto` must select whichever provider is usable (pinned in Task 2 & Task 5).
4. **Partial scrape failures & empty search results:** If 2 of 5 pages return 403/timeout, extraction must fall back to search snippets instead of failing the turn; if all searches return empty, engine emits a clean grounded fallback message (pinned in Task 3 & Task 4).
5. **Follow-up thread context isolation & citation re-indexing:** Follow-up turns in the same thread must see prior Q&A context while keeping each turn's `[1]..[N]` citations strictly bound to that turn's retrieved sources (pinned in Task 4).

---

### Task 1: Branch Setup, Dependencies, Config & Groq Rate Limiter

**Files:**
- Modify: `pyproject.toml`, `.gitignore`
- Create: `.env.example`, `src/config.py`, `src/rate_limiter.py`, `tests/test_config_and_rate_limiter.py`

**Interfaces:**
- Produces:
  - `src.config.Settings` (Pydantic `BaseSettings`), `get_settings() -> Settings`
  - `src.rate_limiter.TokenStats` (dataclass with `prompt_tokens`, `completion_tokens`, `total_tokens`, `elapsed_seconds`, `tokens_per_second` property)
  - `src.rate_limiter.GroqRateLimiter(max_tpm: int, min_delay_sec: float)` with async `acquire(estimated_tokens: int) -> None`, `record_usage(prompt_tokens: int, completion_tokens: int, headers: Mapping[str, str] | None = None) -> None`, `parse_reset_duration(raw: str) -> float`, `stats: TokenStats`

- [ ] **Step 1: Create feature branch `feat/groq-local-perplexity-engine` and update `.gitignore` & `pyproject.toml`**
  - Add `graphify-out/`, `data/`, `.pytest_cache/`, `.ruff_cache/` to `.gitignore`.
  - Remove `crewai[google-genai]` and `crewai-tools` from `pyproject.toml`; add `groq>=0.18.0`, `openai>=1.60.0`, `httpx>=0.28.0`, `trafilatura>=2.0.0`, `beautifulsoup4>=4.12.0`, `duckduckgo-search>=7.0.0`, `pydantic-settings>=2.7.0`, `python-dotenv>=1.2.1`, `fastapi>=0.115.0`, `uvicorn>=0.34.0`, `rich>=13.9.0`; dev group `pytest>=8.3.0`, `pytest-asyncio>=0.25.0`, `ruff>=0.9.0`.
  - Run `uv sync` to update lockfile and `.venv`.
- [ ] **Step 2: Create `.env.example`** with `LLM_PROVIDER=auto`, `GROQ_API_KEY`, `GROQ_FAST_MODEL=llama-3.1-8b-instant`, `GROQ_SMART_MODEL=llama-3.3-70b-versatile`, `GROQ_MAX_TPM=12000`, `GROQ_MIN_DELAY_SEC=0.25`, `LOCAL_BASE_URL=http://localhost:11434/v1`, `LOCAL_API_KEY=ollama`, `LOCAL_MODEL=`, optional `TAVILY_API_KEY=`, `BRAVE_API_KEY=`, `SEARXNG_URL=`, `DATA_DIR=data`, `OUTPUTS_DIR=outputs`.
- [ ] **Step 3: Write failing tests in `tests/test_config_and_rate_limiter.py`**
  - Test `Settings` defaults, env overrides, zero Gemini fields, `active_search_providers()` detection.
  - Test `GroqRateLimiter.parse_reset_duration` (`"1.5s"`, `"500ms"`, `"1m2s"`), rolling TPM throttling, `record_usage` header parsing (`x-ratelimit-remaining-tokens`, `x-ratelimit-reset-tokens`), and `TokenStats.tokens_per_second`.
- [ ] **Step 4: Run `uv run pytest tests/test_config_and_rate_limiter.py -v`** (verify FAIL).
- [ ] **Step 5: Implement `src/config.py` and `src/rate_limiter.py`**.
- [ ] **Step 6: Run `uv run pytest tests/test_config_and_rate_limiter.py -v && uv run ruff check src/config.py src/rate_limiter.py tests/test_config_and_rate_limiter.py`** (verify PASS).
- [ ] **Step 7: Commit milestone** (`feat: replace crewai/gemini deps with groq+local config and rate limiter`).

---

### Task 2: Unified Async LLM Client (Groq + Local AI)

**Files:**
- Create: `src/llm.py`, `tests/test_llm.py`

**Interfaces:**
- Consumes: `src.config.Settings`, `src.rate_limiter.GroqRateLimiter`, `src.rate_limiter.TokenStats`
- Produces:
  - `src.llm.ThinkTagFilter` — stateful streaming filter that strips `<think>...</think>` across arbitrary chunk boundaries
  - `src.llm.LLMResponse` (dataclass: `content: str`, `provider: str`, `model: str`, `prompt_tokens: int`, `completion_tokens: int`, `duration_ms: int`, `tokens_per_second: float`)
  - `src.llm.LLMClient(settings: Settings)` with:
    - `async resolve_provider(preferred: str | None = None) -> Literal["groq", "local"]`
    - `async list_local_models() -> list[str]` (queries Ollama `/api/tags`, falls back to `/v1/models`, returns `[]` if unreachable)
    - `async resolve_model(provider: str, requested_model: str | None = None, tier: Literal["fast", "smart"] = "smart") -> str`
    - `async complete(messages: list[dict], *, provider: str | None = None, model: str | None = None, tier: str = "smart", temperature: float = 0.2, max_tokens: int = 2048) -> LLMResponse`
    - `async complete_json(messages: list[dict], *, provider: str | None = None, model: str | None = None, tier: str = "fast") -> dict`
    - `async stream(messages: list[dict], *, provider: str | None = None, model: str | None = None, tier: str = "smart", temperature: float = 0.2, max_tokens: int = 2048) -> AsyncIterator[str]` (plus `last_metrics: dict` populated after stream finishes)
    - `async check_providers() -> dict` (Groq status + curated models, Local AI reachability + discovered models, active default)

- [ ] **Step 1: Write failing tests in `tests/test_llm.py`**
  - Test `ThinkTagFilter` across split chunks (`"<thi"`, `"nk>internal</th"`, `"ink>Hello world"` → `"Hello world"`).
  - Test `list_local_models()` with mocked Ollama `/api/tags`, fallback to `/v1/models`, and offline connection error returning `[]`.
  - Test `resolve_provider("auto")` picks `"groq"` when key is set, `"local"` when key is absent and local is reachable.
  - Test `complete()` and `stream()` routing to mocked Groq (with rate-limiter invocation & 429 retry) and mocked Local OpenAI client (bypassing Groq rate limiter).
  - Test `complete_json()` strips markdown fences and parses JSON reliably.
- [ ] **Step 2: Run `uv run pytest tests/test_llm.py -v`** (verify FAIL).
- [ ] **Step 3: Implement `src/llm.py`**.
- [ ] **Step 4: Run `uv run pytest tests/test_llm.py -v && uv run ruff check src/llm.py tests/test_llm.py`** (verify PASS).
- [ ] **Step 5: Commit milestone** (`feat: add unified async Groq + Local AI LLM client with Ollama discovery`).

---

### Task 3: Multi-Source Search & SSRF-Guarded Page Extractor

**Files:**
- Create: `src/search.py`, `src/extractor.py`, `tests/test_search_and_extractor.py`

**Interfaces:**
- Consumes: `src.config.Settings`
- Produces:
  - `src.search.SearchResult` (dataclass: `title`, `url`, `domain`, `snippet`, `provider`, `published_date: str | None = None`, `author: str | None = None`)
  - `src.search.canonicalize_url(url: str) -> str`
  - `src.search.SearchOrchestrator(settings: Settings)` with `async search(queries: list[str], *, include_arxiv: bool = False, max_results: int = 8) -> list[SearchResult]` and `active_providers() -> list[str]`
  - `src.extractor.SourceDocument` (dataclass: `idx: int`, `title`, `url`, `domain`, `snippet`, `excerpt`, `author`, `published_date`, `provider`)
  - `src.extractor.is_safe_url(url: str) -> bool`
  - `src.extractor.PageExtractor(max_chars: int = 1200)` with `async extract_all(results: list[SearchResult], *, max_pages: int = 6, max_chars: int | None = None) -> list[SourceDocument]`

- [ ] **Step 1: Write failing tests in `tests/test_search_and_extractor.py`**
  - Test `canonicalize_url` strips `utm_*`, `fbclid`, fragments, trailing slashes.
  - Test `SearchOrchestrator.search` deduplicates identical canonical URLs across DuckDuckGo + Wikipedia + arXiv, caps per-domain dominance, and includes optional Tavily/Brave/SearXNG only when configured.
  - Test `is_safe_url` rejects `file://`, `ftp://`, `http://127.0.0.1`, `http://localhost`, `http://169.254.169.254`, `http://10.0.0.1`, and allows `https://example.com/article`.
  - Test `PageExtractor.extract_all` extracts clean text via `trafilatura`/BeautifulSoup, enforces `max_chars`, and gracefully falls back to `SearchResult.snippet` when a page returns HTTP 403 or times out.
- [ ] **Step 2: Run `uv run pytest tests/test_search_and_extractor.py -v`** (verify FAIL).
- [ ] **Step 3: Implement `src/search.py` and `src/extractor.py`**.
- [ ] **Step 4: Run `uv run pytest tests/test_search_and_extractor.py -v && uv run ruff check src/search.py src/extractor.py tests/test_search_and_extractor.py`** (verify PASS).
- [ ] **Step 5: Commit milestone** (`feat: add multi-source async search and SSRF-guarded page extractor`).

---

### Task 4: SQLite Thread Storage & Async Research Engine (Quick + Deep)

**Files:**
- Create: `src/storage.py`, `src/engine.py`, `tests/test_storage_and_engine.py`

**Interfaces:**
- Consumes: `src.config.Settings`, `src.llm.LLMClient`, `src.search.SearchOrchestrator`, `src.extractor.PageExtractor`, `src.extractor.SourceDocument`
- Produces:
  - `src.storage.ThreadStore(db_path: Path)` with `create_thread(title: str) -> dict`, `list_threads(query: str | None = None) -> list[dict]`, `get_thread(thread_id: str) -> dict | None`, `delete_thread(thread_id: str) -> bool`, `add_turn(...) -> dict`, `export_markdown(thread_id: str) -> str | None`
  - `src.engine.ResearchEvent` (dataclass: `event: str`, `data: dict`)
  - `src.engine.ResearchEngine(settings: Settings, llm: LLMClient, search: SearchOrchestrator, extractor: PageExtractor, store: ThreadStore)` with:
    - `async run(thread_id: str, query: str, *, mode: Literal["quick", "deep"] = "quick", provider: str | None = None, model: str | None = None) -> AsyncIterator[ResearchEvent]`

- [ ] **Step 1: Write failing tests in `tests/test_storage_and_engine.py`**
  - Test `ThreadStore` CRUD, cascade delete, search filtering, multi-turn retrieval, and APA Markdown export.
  - Test `ResearchEngine.run(..., mode="quick")` emits ordered events (`stage` → `queries` → `sources` → `token`... → `followups` → `metrics` → `done`), passes prior thread turns into query planning for follow-ups, and binds `[1]..[N]` strictly to that turn's sources.
  - Test `ResearchEngine.run(..., mode="deep")` executes gap analysis + Round 2 search, streams structured report, and saves `.md` file to `outputs/`.
  - Test empty search results still yield a graceful grounded response + `done` event without crashing.
- [ ] **Step 2: Run `uv run pytest tests/test_storage_and_engine.py -v`** (verify FAIL).
- [ ] **Step 3: Implement `src/storage.py` and `src/engine.py`**.
- [ ] **Step 4: Run `uv run pytest tests/test_storage_and_engine.py -v && uv run ruff check src/storage.py src/engine.py tests/test_storage_and_engine.py`** (verify PASS).
- [ ] **Step 5: Commit milestone** (`feat: add SQLite thread persistence and Quick/Deep async research engine`).

---

### Task 5: FastAPI SSE Server, Rich CLI (`./run`, `./agent`) & CrewAI Cleanup

**Files:**
- Modify: `src/server.py`, `main.py`
- Create: `src/cli.py`, `run`, `agent`, `tests/test_server_and_cli.py`
- Delete: `src/agents.py`, `src/tasks.py`, `src/tools.py`, `src/prompts.py`

**Interfaces:**
- Consumes: `src.config.get_settings`, `src.llm.LLMClient`, `src.search.SearchOrchestrator`, `src.extractor.PageExtractor`, `src.storage.ThreadStore`, `src.engine.ResearchEngine`
- Produces:
  - FastAPI `app` in `src/server.py` with endpoints: `GET /api/health`, `GET /api/providers`, `GET /api/threads`, `POST /api/threads`, `GET /api/threads/{id}`, `DELETE /api/threads/{id}`, `POST /api/threads/{id}/ask` (SSE), `GET /api/threads/{id}/export`
  - Rich CLI in `src/cli.py` (`ask`, `deep`, `serve`, `doctor`) invoked by `main.py`, `./run`, `./agent`

- [ ] **Step 1: Write failing tests in `tests/test_server_and_cli.py`**
  - Test `GET /api/health`, `GET /api/providers` (returns Groq + Local status cleanly even when offline/unconfigured), `POST/GET/DELETE /api/threads`, `POST /api/threads/{id}/ask` SSE framing (`event: ...\ndata: ...\n\n`), and `GET /api/threads/{id}/export`.
  - Test CLI `doctor` command runs cleanly and prints provider/search diagnostics without crashing.
- [ ] **Step 2: Run `uv run pytest tests/test_server_and_cli.py -v`** (verify FAIL).
- [ ] **Step 3: Implement `src/server.py`, `src/cli.py`, `main.py`, executable `./run` and `./agent` wrappers; delete obsolete CrewAI files (`src/agents.py`, `src/tasks.py`, `src/tools.py`, `src/prompts.py`)**.
- [ ] **Step 4: Run `uv run pytest -v && uv run ruff check src tests`** (verify ALL backend tests PASS and lint is clean).
- [ ] **Step 5: Commit milestone** (`feat: add FastAPI SSE server, Rich CLI, and remove legacy CrewAI pipeline`).

---

### Task 6: De-Slopped Perplexity-Grade React + TypeScript Frontend

**Files:**
- Modify: `frontend/package.json`, `frontend/index.html`, `frontend/src/index.css`, `frontend/src/App.tsx`
- Delete: `frontend/src/App.css` (consolidate clean token-based stylesheet in `index.css`)
- Create: `frontend/src/types.ts`, `frontend/src/api.ts`, `frontend/src/components/Sidebar.tsx`, `frontend/src/components/Composer.tsx`, `frontend/src/components/AnswerTurn.tsx`, `frontend/src/components/SourceDrawer.tsx`

**Interfaces:**
- Consumes: Backend REST + SSE API (`/api/providers`, `/api/threads`, `/api/threads/{id}/ask`, `/api/threads/{id}/export`)
- Produces: Compiled `frontend/dist` served at `/` by FastAPI

- [ ] **Step 1: Install `react-markdown` and `remark-gfm` in `frontend/`**.
- [ ] **Step 2: Create `frontend/src/types.ts` and `frontend/src/api.ts`** (typed REST helpers + `AbortController`-aware SSE stream reader parsing `event:` / `data:` frames).
- [ ] **Step 3: Design and implement de-slopped editorial CSS (`frontend/src/index.css`) and HTML title/fonts (`frontend/index.html`)**
  - Warm-paper light theme + crisp slate dark theme toggle (`data-theme`), hairline `1px` borders, ≥4.5:1 contrast, ~70ch prose column, `tabular-nums` for latency/tok/s, monospace strictly for code & telemetry, zero glassmorphism or emoji clutter.
- [ ] **Step 4: Implement modular components (`Sidebar.tsx`, `Composer.tsx`, `AnswerTurn.tsx`, `SourceDrawer.tsx`) and wire `App.tsx`**
  - Home empty state with centered composer, Quick/Deep mode toggle, live Groq/Local provider & model selector, and 4 concise starter prompts.
  - Thread view with live collapsible research steps, horizontal Source Cards strip, `react-markdown` + `remark-gfm` prose with interactive `[n]` citation pills (click opens `SourceDrawer` focused on that source), subtle metrics footer (`provider · model · tok/s · sources`, Copy Markdown, Export APA), 3 clickable follow-up chips, and sticky bottom follow-up composer with Stop button during streaming.
- [ ] **Step 5: Verify `cd frontend && npm run build && npm run lint`** (verify zero TypeScript, Vite, or ESLint errors).
- [ ] **Step 6: Commit milestone** (`feat: rebuild frontend as de-slopped Perplexity-style streaming workbench`).

---

### Task 7: Documentation, Full Verification, Live Check, Snyk Scan & PR

**Files:**
- Modify: `README.md`
- Create: `handoff.md`

- [ ] **Step 1: Write crisp `README.md`** (quick start for Groq + Ollama/Local AI, CLI usage, UI screenshots/workflow, env vars, architecture overview) and `handoff.md`.
- [ ] **Step 2: Run full backend + frontend verification:**
  - `uv run pytest -v`
  - `uv run ruff check src tests`
  - `cd frontend && npm run build && npm run lint`
  - `./run doctor` (verify live Ollama `qwen3.5:4b` detection + Groq key check + search providers)
- [ ] **Step 3: Live end-to-end verification:** start `./run serve` briefly, verify `/api/health`, `/api/providers`, and live UI rendering on desktop & mobile viewports; shut down cleanly.
- [ ] **Step 4: Run Snyk code scan (`Snyk__snyk_code_scan`)** on `/Users/abc/Desktop/Projects/Agents/research-agent` and fix any findings.
- [ ] **Step 5: Verify `git status` excludes `graphify-out/`, `data/`, `.env`; commit docs; push `feat/groq-local-perplexity-engine` and open PR with `gh pr create`; monitor CI checks until green.**
