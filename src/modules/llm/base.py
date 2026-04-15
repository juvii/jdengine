"""Abstract LLM interface and response types."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class TranslationResult:
    """Parsed result from a translation API call."""

    title: str = ""
    body: str = ""
    summary: str = ""
    raw_response: str = ""

    # Usage tracking
    tokens_input: int = 0
    tokens_output: int = 0
    model: str = ""
    duration_ms: int = 0

    # Rate limit headers from response
    rate_limit_headers: dict[str, str] = field(default_factory=dict)

    # DeepSeek prefix cache tracking
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0

    # Truncation detection (finish_reason == "length")
    truncated: bool = False


@dataclass
class ExtractionResult:
    """Parsed result from a glossary extraction API call."""

    terms: list[dict] = field(default_factory=list)
    raw_response: str = ""
    tokens_input: int = 0
    tokens_output: int = 0
    model: str = ""
    provider: str = ""
    truncated: bool = False


class AbstractLLM(ABC):
    """Interface for LLM connectors."""

    @abstractmethod
    async def translate(self, messages: list[dict[str, str]], **kwargs) -> TranslationResult:
        """Send translation prompt and parse the structured response."""
        ...

    @abstractmethod
    async def extract_terms(self, messages: list[dict[str, str]], **kwargs) -> ExtractionResult:
        """Send extraction prompt and parse the term list."""
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Verify the API is reachable."""
        ...
