"""Custom exception types for JDEngine."""


class JDEngineError(Exception):
    """Base exception for all JDEngine errors."""


class ConfigError(JDEngineError):
    """Invalid or missing configuration."""


class DatabaseError(JDEngineError):
    """Database operation failure."""


class ScraperError(JDEngineError):
    """Scraping/ingestion failure."""

    def __init__(self, message: str, url: str = "", status_code: int = 0):
        super().__init__(message)
        self.url = url
        self.status_code = status_code


class LLMError(JDEngineError):
    """LLM API call failure."""

    def __init__(self, message: str, model: str = "", retryable: bool = False):
        super().__init__(message)
        self.model = model
        self.retryable = retryable


class RateLimitError(LLMError):
    """API rate limit exceeded."""

    def __init__(self, message: str, retry_after: float = 0, **kwargs):
        super().__init__(message, retryable=True, **kwargs)
        self.retry_after = retry_after


class GlossaryError(JDEngineError):
    """Glossary processing failure."""


class PipelineError(JDEngineError):
    """Translation pipeline failure."""


class ExportError(JDEngineError):
    """Output export failure."""
