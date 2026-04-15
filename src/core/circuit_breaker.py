"""Provider circuit breaker with automatic cooldown."""

import logging
import time

logger = logging.getLogger(__name__)


class ProviderCircuitBreaker:
    """Track provider availability with automatic cooldown.

    When a provider times out or returns 5xx, trip it for `cooldown_seconds`.
    After cooldown, allow one retry (half-open). Success resets; failure re-trips.
    """

    def __init__(self, cooldown_seconds: float = 3600):
        self._tripped: dict[str, float] = {}  # provider_name → trip timestamp
        self._cooldown = cooldown_seconds

    def is_available(self, provider: str) -> bool:
        if provider not in self._tripped:
            return True
        elapsed = time.time() - self._tripped[provider]
        return elapsed >= self._cooldown

    def trip(self, provider: str) -> None:
        logger.warning(
            "Circuit breaker tripped for %s (cooldown %.0fs)",
            provider, self._cooldown,
        )
        self._tripped[provider] = time.time()

    def reset(self, provider: str) -> None:
        if provider in self._tripped:
            logger.info("Circuit breaker reset for %s", provider)
        self._tripped.pop(provider, None)

    def resolve(
        self,
        cascade: list[str],
        available_providers: set[str],
    ) -> str | None:
        """Return first available provider from cascade, or None."""
        for name in cascade:
            if name in available_providers and self.is_available(name):
                return name
        return None
