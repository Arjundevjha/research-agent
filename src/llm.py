"""Unified async LLM client supporting Groq Cloud and Local AI (Ollama / OpenAI-compatible)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from groq import AsyncGroq, RateLimitError
from openai import AsyncOpenAI

from src.config import Settings
from src.rate_limiter import GroqRateLimiter

logger = logging.getLogger(__name__)

CURATED_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
]

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_NON_RETRYABLE_STATUS_CODES = {400, 401, 403, 404}


class ThinkTagFilter:
    """Stateful streaming filter that strips <think>...</think> across chunk boundaries."""

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []

        while self._buf:
            if self._in_think:
                close_idx = self._buf.find(_CLOSE_TAG)
                if close_idx != -1:
                    self._buf = self._buf[close_idx + len(_CLOSE_TAG) :]
                    self._in_think = False
                else:
                    # Keep only a tail that could match a prefix of </think>
                    keep = len(_CLOSE_TAG) - 1
                    if len(self._buf) > keep:
                        self._buf = self._buf[-keep:]
                    break
            else:
                open_idx = self._buf.find(_OPEN_TAG)
                if open_idx != -1:
                    if open_idx > 0:
                        out.append(self._buf[:open_idx])
                    self._buf = self._buf[open_idx + len(_OPEN_TAG) :]
                    self._in_think = True
                else:
                    # Check if the tail could be a partial prefix of <think>
                    hold = 0
                    max_check = min(len(self._buf), len(_OPEN_TAG) - 1)
                    for k in range(max_check, 0, -1):
                        if _OPEN_TAG.startswith(self._buf[-k:]):
                            hold = k
                            break
                    if hold:
                        if len(self._buf) > hold:
                            out.append(self._buf[:-hold])
                            self._buf = self._buf[-hold:]
                        break
                    out.append(self._buf)
                    self._buf = ""

        return "".join(out)

    def flush(self) -> str:
        if self._in_think:
            self._buf = ""
            return ""
        remaining = self._buf
        self._buf = ""
        return remaining


@dataclass
class LLMResponse:
    """Completed LLM response with provider telemetry."""

    content: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_ms: int = 0
    tokens_per_second: float = 0.0


def _estimate_tokens(messages: list[dict[str, Any]]) -> int:
    total_chars = sum(len(str(m.get("content", ""))) for m in messages)
    return max(64, total_chars // 4)


def _strip_think_tags(text: str) -> str:
    filt = ThinkTagFilter()
    return (filt.feed(text) + filt.flush()).strip()


def _parse_json_payload(raw: str) -> dict[str, Any]:
    cleaned = _strip_think_tags(raw)
    match = _JSON_FENCE_RE.search(cleaned)
    if match:
        cleaned = match.group(1).strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    # Fallback: extract first {...} block
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(cleaned[start : end + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return {}


class LLMClient:
    """Unified async client for Groq Cloud and Local AI (Ollama / OpenAI-compatible)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.rate_limiter = GroqRateLimiter(
            max_tpm=settings.groq_max_tpm,
            min_delay_sec=settings.groq_min_delay_sec,
        )
        self._groq_client: Any = None
        self._local_client: Any = None
        self.last_metrics: dict[str, Any] = {}

    def _get_groq_client(self) -> AsyncGroq:
        if self._groq_client is None:
            if not self.settings.has_groq_key:
                raise RuntimeError(
                    "GROQ_API_KEY is not configured. Add it to .env or switch provider to 'local'."
                )
            self._groq_client = AsyncGroq(api_key=self.settings.groq_api_key.strip())
        return self._groq_client

    def _get_local_client(self) -> AsyncOpenAI:
        if self._local_client is None:
            self._local_client = AsyncOpenAI(
                base_url=self.settings.local_base_url.rstrip("/"),
                api_key=self.settings.local_api_key or "ollama",
            )
        return self._local_client

    async def resolve_provider(self, preferred: str | None = None) -> Literal["groq", "local"]:
        choice = (preferred or self.settings.llm_provider or "auto").strip().lower()
        if choice == "groq":
            return "groq"
        if choice == "local":
            return "local"
        return "groq" if self.settings.has_groq_key else "local"

    async def list_local_models(self) -> list[str]:
        """Discover installed local models via Ollama /api/tags, falling back to /v1/models."""
        base = self.settings.local_base_url.rstrip("/")
        ollama_root = base.removesuffix("/v1")

        async with httpx.AsyncClient(timeout=2.5) as http:
            try:
                resp = await http.get(f"{ollama_root}/api/tags")
                if resp.status_code == 200:
                    payload = resp.json()
                    models = [m["name"] for m in payload.get("models", []) if m.get("name")]
                    if models:
                        return models
            except (httpx.HTTPError, ValueError) as exc:
                logger.debug("Ollama /api/tags probe failed: %s", exc)

            try:
                headers = {}
                if self.settings.local_api_key:
                    headers["Authorization"] = f"Bearer {self.settings.local_api_key}"
                resp = await http.get(f"{base}/models", headers=headers)
                if resp.status_code == 200:
                    payload = resp.json()
                    return [m["id"] for m in payload.get("data", []) if m.get("id")]
            except (httpx.HTTPError, ValueError) as exc:
                logger.debug("Local /v1/models probe failed: %s", exc)

        return []

    async def resolve_model(
        self,
        provider: str,
        requested_model: str | None = None,
        tier: Literal["fast", "smart"] = "smart",
    ) -> str:
        if requested_model and requested_model.strip():
            return requested_model.strip()

        if provider == "groq":
            return (
                self.settings.groq_fast_model
                if tier == "fast"
                else self.settings.groq_smart_model
            )

        if self.settings.local_model.strip():
            return self.settings.local_model.strip()

        discovered = await self.list_local_models()
        if discovered:
            return discovered[0]
        return "qwen3.5:4b"

    async def _call_with_retry(self, fn: Any, provider: str, estimated_tokens: int) -> Any:
        max_attempts = 4 if provider == "groq" else 2
        backoff = 1.5
        for attempt in range(max_attempts):
            if provider == "groq":
                await self.rate_limiter.acquire(estimated_tokens=estimated_tokens)
            try:
                return await fn()
            except RateLimitError as exc:
                if attempt == max_attempts - 1:
                    raise
                retry_after = backoff * (2**attempt)
                resp = getattr(exc, "response", None)
                if resp is not None:
                    hdr = resp.headers.get("retry-after")
                    if hdr:
                        try:
                            retry_after = max(0.5, min(float(hdr), 20.0))
                        except ValueError:
                            pass
                await asyncio.sleep(retry_after)
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code is None:
                    resp = getattr(exc, "response", None)
                    status_code = getattr(resp, "status_code", None)
                if (
                    status_code in _NON_RETRYABLE_STATUS_CODES
                    or attempt == max_attempts - 1
                    or provider != "groq"
                ):
                    raise
                await asyncio.sleep(backoff)

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        provider: str | None = None,
        model: str | None = None,
        tier: Literal["fast", "smart"] = "smart",
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        resolved_provider = await self.resolve_provider(provider)
        resolved_model = await self.resolve_model(resolved_provider, model, tier=tier)
        estimated = _estimate_tokens(messages)
        client = (
            self._get_groq_client() if resolved_provider == "groq" else self._get_local_client()
        )

        t0 = time.monotonic()
        resp = await self._call_with_retry(
            lambda: client.chat.completions.create(
                model=resolved_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            ),
            provider=resolved_provider,
            estimated_tokens=estimated,
        )
        elapsed = max(0.001, time.monotonic() - t0)

        raw_content = resp.choices[0].message.content or ""
        cleaned = _strip_think_tags(raw_content)
        usage = getattr(resp, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or estimated)
        completion_tokens = int(
            getattr(usage, "completion_tokens", 0) or max(1, len(cleaned) // 4)
        )

        if resolved_provider == "groq":
            self.rate_limiter.record_usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_seconds=elapsed,
            )

        tps = completion_tokens / elapsed if elapsed > 0 else 0.0
        return LLMResponse(
            content=cleaned,
            provider=resolved_provider,
            model=resolved_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            duration_ms=int(elapsed * 1000),
            tokens_per_second=round(tps, 1),
        )

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        provider: str | None = None,
        model: str | None = None,
        tier: Literal["fast", "smart"] = "fast",
    ) -> dict[str, Any]:
        resp = await self.complete(
            messages,
            provider=provider,
            model=model,
            tier=tier,
            temperature=0.1,
            max_tokens=1024,
        )
        return _parse_json_payload(resp.content)

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        provider: str | None = None,
        model: str | None = None,
        tier: Literal["fast", "smart"] = "smart",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        metrics_out: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        resolved_provider = await self.resolve_provider(provider)
        resolved_model = await self.resolve_model(resolved_provider, model, tier=tier)
        estimated = _estimate_tokens(messages)
        client = (
            self._get_groq_client() if resolved_provider == "groq" else self._get_local_client()
        )

        t0 = time.monotonic()
        stream_obj = await self._call_with_retry(
            lambda: client.chat.completions.create(
                model=resolved_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            ),
            provider=resolved_provider,
            estimated_tokens=estimated,
        )

        think_filter = ThinkTagFilter()
        emitted_chars = 0
        prompt_tokens = estimated
        completion_tokens = 0

        async for chunk in stream_obj:
            usage = getattr(chunk, "usage", None)
            if usage:
                if getattr(usage, "prompt_tokens", None):
                    prompt_tokens = int(usage.prompt_tokens)
                if getattr(usage, "completion_tokens", None):
                    completion_tokens = int(usage.completion_tokens)

            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            text = getattr(delta, "content", None) if delta else None
            if not text:
                continue

            filtered = think_filter.feed(text)
            if filtered:
                emitted_chars += len(filtered)
                yield filtered

        tail = think_filter.flush()
        if tail:
            emitted_chars += len(tail)
            yield tail

        elapsed = max(0.001, time.monotonic() - t0)
        if completion_tokens == 0:
            completion_tokens = max(1, emitted_chars // 4)

        if resolved_provider == "groq":
            self.rate_limiter.record_usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_seconds=elapsed,
            )

        call_metrics = {
            "provider": resolved_provider,
            "model": resolved_model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "duration_ms": int(elapsed * 1000),
            "tokens_per_second": round(completion_tokens / elapsed, 1),
        }
        if metrics_out is not None:
            metrics_out.update(call_metrics)
        self.last_metrics = call_metrics

    async def check_providers(self) -> dict[str, Any]:
        """Return live availability and models for Groq and Local AI."""
        local_models = await self.list_local_models()
        default_provider = await self.resolve_provider()
        default_local_model = (
            self.settings.local_model.strip()
            or (local_models[0] if local_models else "qwen3.5:4b")
        )
        groq_models = list(
            dict.fromkeys(
                [self.settings.groq_smart_model, self.settings.groq_fast_model]
                + CURATED_GROQ_MODELS
            )
        )
        return {
            "default_provider": default_provider,
            "groq": {
                "available": self.settings.has_groq_key,
                "default_model": self.settings.groq_smart_model,
                "fast_model": self.settings.groq_fast_model,
                "models": groq_models,
            },
            "local": {
                "available": len(local_models) > 0,
                "base_url": self.settings.local_base_url,
                "default_model": default_local_model,
                "models": local_models,
            },
            "search_providers": self.settings.active_search_providers(),
        }
