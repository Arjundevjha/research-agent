"""Async Groq TPM/RPM/TPS rate-limit governor and telemetry tracker."""

from __future__ import annotations

import asyncio
import re
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h)")


@dataclass
class TokenStats:
    """Cumulative token and throughput metrics."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_seconds: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def tokens_per_second(self) -> float:
        if self.elapsed_seconds <= 0 or self.completion_tokens <= 0:
            return 0.0
        return self.completion_tokens / self.elapsed_seconds


class GroqRateLimiter:
    """Enforces Groq TPM budgets, minimum pacing delay, and server reset headers."""

    def __init__(self, max_tpm: int = 12000, min_delay_sec: float = 0.25) -> None:
        self.max_tpm = max_tpm
        self.min_delay_sec = min_delay_sec
        self.stats = TokenStats()
        self.remaining_tokens: int | None = None
        self._reset_until: float = 0.0
        self._last_request_at: float = 0.0
        self._window: deque[tuple[float, int]] = deque()
        self._lock = asyncio.Lock()

    @staticmethod
    def parse_reset_duration(raw: str) -> float:
        """Parse Groq reset duration strings like '1.5s', '500ms', or '1m2s' into seconds."""
        if not raw:
            return 0.0
        total = 0.0
        for value_str, unit in _DURATION_PART_RE.findall(raw.strip().lower()):
            value = float(value_str)
            if unit == "ms":
                total += value / 1000.0
            elif unit == "s":
                total += value
            elif unit == "m":
                total += value * 60.0
            elif unit == "h":
                total += value * 3600.0
        return total

    def _prune_window(self, now: float) -> int:
        cutoff = now - 60.0
        while self._window and self._window[0][0] < cutoff:
            self._window.popleft()
        return sum(tokens for _, tokens in self._window)

    async def acquire(self, estimated_tokens: int = 1000) -> None:
        """Wait if needed to stay within min_delay, server reset window, and rolling TPM."""
        async with self._lock:
            now = time.monotonic()

            if self._last_request_at > 0 and self.min_delay_sec > 0:
                gap = now - self._last_request_at
                if gap < self.min_delay_sec:
                    await asyncio.sleep(self.min_delay_sec - gap)
                    now = time.monotonic()

            if (
                self.remaining_tokens is not None
                and self.remaining_tokens < estimated_tokens
                and self._reset_until > now
            ):
                await asyncio.sleep(min(self._reset_until - now, 30.0))
                now = time.monotonic()

            used_in_window = self._prune_window(now)
            if used_in_window + estimated_tokens > self.max_tpm and self._window:
                oldest_ts = self._window[0][0]
                wait_sec = max(0.05, min(60.0 - (now - oldest_ts), 15.0))
                await asyncio.sleep(wait_sec)
                now = time.monotonic()
                self._prune_window(now)

            self._last_request_at = now

    def record_usage(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        headers: Mapping[str, str] | None = None,
        elapsed_seconds: float = 0.0,
    ) -> None:
        """Record actual usage and update remaining-token limits from Groq response headers."""
        now = time.monotonic()
        total = max(0, prompt_tokens) + max(0, completion_tokens)
        self.stats.prompt_tokens += max(0, prompt_tokens)
        self.stats.completion_tokens += max(0, completion_tokens)
        self.stats.elapsed_seconds += max(0.0, elapsed_seconds)

        if total > 0:
            self._window.append((now, total))

        if headers:
            lowered = {k.lower(): v for k, v in headers.items()}
            rem = lowered.get("x-ratelimit-remaining-tokens")
            if rem is not None:
                try:
                    self.remaining_tokens = int(rem)
                except ValueError:
                    pass
            reset_raw = lowered.get("x-ratelimit-reset-tokens")
            if reset_raw:
                reset_sec = self.parse_reset_duration(reset_raw)
                if reset_sec > 0:
                    self._reset_until = now + reset_sec
