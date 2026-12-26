# Research Agent

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

A fast, Perplexity-style web & academic research workbench and CLI powered by **Groq** and **Local AI** (Ollama, LM Studio, `llama.cpp`, vLLM) — with zero Gemini dependencies.

## Features

- **Quick Search (default):** Query planning, parallel multi-source search, clean article extraction, live token streaming, clickable `[n]` inline citations, source inspector drawer, and contextual follow-up threads.
- **Deep Research mode:** Multi-round search with automated gap analysis and full Markdown reports with APA 7th Edition references saved to `outputs/`.
- **Groq + Local AI parity:**
  - **Groq Cloud** with async TPM/RPM rate-limit governance, HTTP 429 `Retry-After` backoff, and `tokens/sec` telemetry.
  - **Local AI** with automatic Ollama model discovery (`/api/tags` + `/v1/models` fallback) and clean `<think>` tag filtering for reasoning models (`qwen3.5:4b`, `deepseek-r1`, etc.).
  - Switch providers and models live per turn in the web UI or CLI.
- **Free built-in search + optional APIs:** DuckDuckGo, Wikipedia, and arXiv work out of the box with zero API keys. Automatically activates Tavily, Brave, or SearXNG when configured in `.env`.
- **SQLite thread persistence:** Multi-turn follow-up conversations with Markdown/APA export.

## Quick Start

1. **Install dependencies:**
   ```bash
   uv sync
   cd frontend && npm install && npm run build && cd ..
   ```
2. **Configure `.env`:**
   ```bash
   cp .env.example .env
   ```
   Set `GROQ_API_KEY` for Groq Cloud, or leave `LLM_PROVIDER=auto` / `local` with Ollama running locally.
3. **Verify your setup:**
   ```bash
   ./run doctor
   ```
4. **Launch the web workbench:**
   ```bash
   ./run serve
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

## CLI Usage

```bash
# Fast web-grounded Q&A (uses default provider: Groq if key set, else Local AI)
./run ask "Compare solid-state battery timelines across Toyota and CATL"

# Force Local AI (Ollama) with a specific model
./run ask "Explain attention sinks in LLMs" --provider local --model qwen3.5:4b

# Multi-round Deep Research report (saved to outputs/)
./run deep "Fusion energy milestones 2025-2026" --provider groq

# Diagnostics
./run doctor
```

## Architecture

- `src/config.py` — Pydantic settings (`.env`, zero Gemini/OpenRouter).
- `src/rate_limiter.py` — Async Groq TPM/RPM/TPS governor.
- `src/llm.py` — Unified async client for Groq & Local AI (`ThinkTagFilter`, Ollama auto-discovery).
- `src/search.py` — Parallel search across DuckDuckGo, Wikipedia, arXiv (+ optional Tavily/Brave/SearXNG).
- `src/extractor.py` — Concurrent SSRF-guarded `httpx` + `trafilatura`/BeautifulSoup extraction.
- `src/engine.py` — Quick & Deep research orchestrator emitting typed SSE events.
- `src/storage.py` — SQLite thread, turn, and source persistence + APA Markdown export.
- `src/server.py` — FastAPI REST + SSE streaming server & static frontend host.
- `src/cli.py` — Rich CLI wrapped by `./run` and `./agent`.
- `frontend/` — React 19 + TypeScript + Vite editorial workbench.

## Development

```bash
uv run pytest -v
uv run ruff check src tests main.py
cd frontend && npm run build && npm run lint
```
