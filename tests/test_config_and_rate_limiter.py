"""Tests for Settings config and async GroqRateLimiter."""

import time
from pathlib import Path

import pytest

from src.config import Settings, get_settings
from src.rate_limiter import GroqRateLimiter, TokenStats


def test_settings_defaults_and_zero_gemini(monkeypatch: pytest.MonkeyPatch):
    for key in (
        "LLM_PROVIDER",
        "GROQ_API_KEY",
        "GROQ_FAST_MODEL",
        "GROQ_SMART_MODEL",
        "LOCAL_BASE_URL",
        "LOCAL_MODEL",
        "TAVILY_API_KEY",
        "BRAVE_API_KEY",
        "SEARXNG_URL",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)
    assert settings.llm_provider == "auto"
    assert settings.groq_fast_model == "llama-3.1-8b-instant"
    assert settings.groq_smart_model == "llama-3.3-70b-versatile"
    assert settings.groq_max_tpm == 12000
    assert settings.local_base_url == "http://localhost:11434/v1"
    assert not hasattr(settings, "gemini_api_key")
    assert not hasattr(settings, "openrouter_api_key")
    assert settings.active_search_providers() == ["duckduckgo", "wikipedia", "arxiv"]


def test_settings_optional_search_providers():
    settings = Settings(
        _env_file=None,
        tavily_api_key="tvly-test",
        brave_api_key="BSA-test",
        searxng_url="http://localhost:8080",
    )
    providers = settings.active_search_providers()
    assert "tavily" in providers
    assert "brave" in providers
    assert "searxng" in providers
    assert isinstance(settings.db_path, Path)


def test_get_settings_returns_settings():
    s = get_settings()
    assert isinstance(s, Settings)


def test_legacy_google_provider_normalizes_to_auto():
    settings = Settings(_env_file=None, llm_provider="google")  # type: ignore[arg-type]
    assert settings.llm_provider == "auto"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.5s", 1.5),
        ("500ms", 0.5),
        ("1m2s", 62.0),
        ("2m", 120.0),
        ("250ms", 0.25),
        ("", 0.0),
        ("invalid", 0.0),
    ],
)
def test_parse_reset_duration(raw: str, expected: float):
    assert GroqRateLimiter.parse_reset_duration(raw) == pytest.approx(expected)


def test_token_stats_tokens_per_second():
    stats = TokenStats(prompt_tokens=400, completion_tokens=200, elapsed_seconds=2.0)
    assert stats.total_tokens == 600
    assert stats.tokens_per_second == pytest.approx(100.0)

    zero_stats = TokenStats()
    assert zero_stats.tokens_per_second == 0.0


async def test_rate_limiter_acquire_and_record_usage():
    limiter = GroqRateLimiter(max_tpm=1000, min_delay_sec=0.0)
    await limiter.acquire(estimated_tokens=300)
    limiter.record_usage(
        prompt_tokens=200,
        completion_tokens=100,
        headers={
            "x-ratelimit-remaining-tokens": "700",
            "x-ratelimit-reset-tokens": "50ms",
        },
        elapsed_seconds=0.5,
    )
    assert limiter.stats.total_tokens == 300
    assert limiter.stats.completion_tokens == 100
    assert limiter.stats.tokens_per_second == pytest.approx(200.0)
    assert limiter.remaining_tokens == 700


async def test_rate_limiter_respects_min_delay():
    limiter = GroqRateLimiter(max_tpm=12000, min_delay_sec=0.05)
    t0 = time.monotonic()
    await limiter.acquire(estimated_tokens=100)
    await limiter.acquire(estimated_tokens=100)
    elapsed = time.monotonic() - t0
    assert elapsed >= 0.04
