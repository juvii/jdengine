"""Dual token bucket rate limiter for API throttling.

Enforces both RPM (requests/minute) and TPM (tokens/minute) simultaneously.
Adaptive: syncs from API response headers when available.
"""

import asyncio
import logging
import time

logger = logging.getLogger(__name__)


class TokenBucket:
    """Async-compatible token bucket with refill."""

    def __init__(self, rate: float, capacity: float):
        """
        Args:
            rate: Tokens added per second.
            capacity: Maximum burst capacity.
        """
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    def _refill(self):
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        self.last_refill = now

    async def acquire(self, tokens: float = 1.0):
        """Wait until `tokens` are available, then consume them."""
        while True:
            async with self._lock:
                self._refill()
                if self.tokens >= tokens:
                    self.tokens -= tokens
                    return
                deficit = tokens - self.tokens
                wait_time = deficit / self.rate if self.rate > 0 else 1.0

            logger.debug("Rate limiter waiting %.2fs for %.0f tokens", wait_time, tokens)
            await asyncio.sleep(min(wait_time, 10.0))

    def return_tokens(self, tokens: float):
        """Return overestimated tokens back to the bucket."""
        self.tokens = min(self.capacity, self.tokens + tokens)


class DualRateLimiter:
    """Enforces both RPM and TPM limits simultaneously.

    RPM bucket uses a small burst capacity (max 2) so requests are paced
    evenly across the minute instead of allowing a burst of RPM requests
    at startup.  This prevents 429s when concurrency is high.
    """

    def __init__(self, rpm: int = 60, tpm: int = 1_000_000):
        # Burst capacity of 1 — strictly one request at a time, no burst.
        # A capacity of 2 was causing 429s when providers enforce sub-minute windows.
        self.rpm_bucket = TokenBucket(
            rate=rpm / 60.0,
            capacity=1.0,
        )
        self.tpm_bucket = TokenBucket(
            rate=tpm / 60.0,
            capacity=float(tpm),
        )
        self._rpm = rpm
        self._tpm = tpm

    @property
    def rpm(self) -> int:
        return self._rpm

    async def acquire(self, estimated_tokens: int):
        """Acquire permission for one request consuming estimated_tokens.

        Blocks until both RPM and TPM budgets allow it.
        """
        await asyncio.gather(
            self.rpm_bucket.acquire(1),
            self.tpm_bucket.acquire(estimated_tokens),
        )

    def report_actual_usage(self, actual_tokens: int, estimated_tokens: int):
        """Adjust if actual usage differed from estimate."""
        diff = estimated_tokens - actual_tokens
        if diff > 0:
            self.tpm_bucket.return_tokens(diff)

    def update_from_headers(self, headers: dict[str, str]):
        """Sync bucket state from API rate limit response headers."""
        remaining_req = headers.get("x-ratelimit-remaining-requests")
        remaining_tok = headers.get("x-ratelimit-remaining-tokens")

        if remaining_req is not None:
            try:
                val = int(remaining_req)
                self.rpm_bucket.tokens = min(val, self.rpm_bucket.capacity)
                self.rpm_bucket.last_refill = time.monotonic()
            except ValueError:
                pass

        if remaining_tok is not None:
            try:
                val = int(remaining_tok)
                self.tpm_bucket.tokens = min(val, self.tpm_bucket.capacity)
                self.tpm_bucket.last_refill = time.monotonic()
            except ValueError:
                pass
