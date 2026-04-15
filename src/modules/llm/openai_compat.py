"""OpenAI-compatible LLM connector.

Works with DeepSeek, Ollama (OpenAI-compat mode), vLLM, and any
provider that implements the OpenAI Chat Completions API.
"""

import json
import logging
import re
import time
from urllib.parse import urlparse

import httpx
import openai

from src.core.exceptions import LLMError, RateLimitError
from src.modules.llm.base import AbstractLLM, ExtractionResult, TranslationResult
from src.modules.llm.response_sanitizer import unwrap_json_like_translation

logger = logging.getLogger(__name__)


def _is_local_base_url(base_url: str) -> bool:
    try:
        parsed = urlparse(base_url)
    except Exception:
        return False
    host = (parsed.hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def _normalize_base_url(base_url: str) -> str:
    """Normalize local OpenAI-compatible URLs to include /v1 if omitted."""
    cleaned = (base_url or "").strip()
    if not cleaned:
        return cleaned
    if not _is_local_base_url(cleaned):
        return cleaned

    parsed = urlparse(cleaned)
    path = (parsed.path or "").rstrip("/")
    if not path:
        return cleaned.rstrip("/") + "/v1"
    return cleaned


def _parse_json_response(raw_text: str) -> dict | None:
    """Parse JSON with fallback for DeepSeek bugs (empty, markdown fences, trailing newlines).

    Also handles reasoning-model output (e.g. <think>...</think> prefix).
    """
    if not raw_text or not raw_text.strip():
        return None

    text = raw_text.strip()

    # Strip reasoning model tags (e.g. DeepSeek-R1, QwQ)
    think_match = re.search(r"</think>\s*", text)
    if think_match:
        text = text[think_match.end():].strip()

    # Strip markdown fences
    fence_pattern = r"^```(?:json)?\s*\n?(.*?)\n?```$"
    match = re.match(fence_pattern, text, re.DOTALL)
    if match:
        text = match.group(1).strip()

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: extract JSON object/array with regex
    json_pattern = r"(\{.*\}|\[.*\])"
    match = re.search(json_pattern, text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    return None


def _unwrap_term_list(parsed: dict | list) -> list[dict]:
    """Extract a list of term dicts from a parsed JSON structure."""
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        for key in ("terms", "data", "entities", "properNouns", "专有名词"):
            candidate = parsed.get(key)
            if isinstance(candidate, list):
                return candidate
        # Fallback: first list-valued field with dict elements
        for val in parsed.values():
            if isinstance(val, list) and val and isinstance(val[0], dict):
                return val
    return []


def _parse_raw_terms(raw_text: str) -> list[dict]:
    """Parse term list from raw string output (no JSON-mode guarantee).

    Tries multiple strategies with increasing aggressiveness:
    1. Standard JSON parse via _parse_json_response
    2. Depth-tracked bracket matching to find the outermost [...] array
    3. Line-by-line extraction of individual {"source": ...} objects
    """
    if not raw_text or not raw_text.strip():
        return []

    # Strategy 1: standard parse (handles fences, thinking tags, etc.)
    parsed = _parse_json_response(raw_text)
    if parsed is not None:
        terms = _unwrap_term_list(parsed)
        if terms:
            return terms
        # Single-term object
        if isinstance(parsed, dict) and ("source" in parsed or "name" in parsed):
            return [parsed]

    # Strategy 2: depth-tracked bracket matching
    # The greedy regex in _parse_json_response can fail when there's trailing
    # text after the JSON array.  Track bracket depth to find the real boundary.
    text = raw_text.strip()
    think_match = re.search(r"</think>\s*", text)
    if think_match:
        text = text[think_match.end():].strip()

    start = text.find("[")
    if start >= 0:
        depth = 0
        end = -1
        in_string = False
        escape_next = False
        for i in range(start, len(text)):
            ch = text[i]
            if escape_next:
                escape_next = False
                continue
            if ch == "\\":
                escape_next = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end > start:
            candidate = text[start : end + 1]
            try:
                result = json.loads(candidate)
                if isinstance(result, list):
                    return result
            except json.JSONDecodeError:
                # Try fixing trailing comma before ]
                fixed = re.sub(r",\s*\]", "]", candidate)
                try:
                    result = json.loads(fixed)
                    if isinstance(result, list):
                        return result
                except json.JSONDecodeError:
                    pass

    # Strategy 3: extract individual {...} objects containing "source"
    terms: list[dict] = []
    for m in re.finditer(r'\{[^{}]*?"source"\s*:\s*"[^"]*?"[^{}]*?\}', text):
        try:
            obj = json.loads(m.group())
            if isinstance(obj, dict) and "source" in obj:
                terms.append(obj)
        except json.JSONDecodeError:
            continue

    return terms


class OpenAICompatibleLLM(AbstractLLM):
    """Async LLM client using the openai Python SDK."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.3,
        top_p: float | None = None,
        presence_penalty: float | None = None,
        max_tokens: int = 4096,
        frequency_penalty: float = 0.0,
        no_frequency_penalty: bool = False,
        timeout: float = 300.0,
        no_json_mode: bool = False,
        extra_body: dict | None = None,
        system_prefix: str = "",
    ):
        normalized_base_url = _normalize_base_url(base_url)
        key = (api_key or "").strip()
        if not key:
            if _is_local_base_url(normalized_base_url):
                key = "local"
            else:
                raise LLMError(
                    f"API key is required for {base_url}",
                    model=model,
                    retryable=False,
                )

        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.presence_penalty = presence_penalty
        self.max_tokens = max_tokens
        self.frequency_penalty = frequency_penalty
        self.no_frequency_penalty = no_frequency_penalty
        self.timeout = timeout
        self.no_json_mode = no_json_mode
        self.extra_body = extra_body or {}
        self.system_prefix = system_prefix
        self.client = openai.AsyncOpenAI(
            base_url=normalized_base_url,
            api_key=key,
            timeout=httpx.Timeout(timeout, connect=10.0),
            max_retries=0,  # We handle retries ourselves; SDK auto-retry causes 429 snowball
        )

    async def translate(self, messages: list[dict[str, str]], **kwargs) -> TranslationResult:
        """Send translation prompt via streaming, parse JSON response with retry on parse failure.

        Streaming lets us detect truncation early (finish_reason == "length")
        and report it via TranslationResult.truncated so the caller can re-split.
        """
        max_retries = kwargs.get("json_retry", 2)

        for attempt in range(max_retries + 1):
            start = time.monotonic()

            if self.system_prefix:
                messages = [
                    {**m, "content": self.system_prefix + m["content"]} if m.get("role") == "system" else m
                    for m in messages
                ]

            request_args = {
                "model": self.model,
                "messages": messages,
                "temperature": kwargs.get("temperature", self.temperature),
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if not self.no_frequency_penalty:
                request_args["frequency_penalty"] = self.frequency_penalty
            if self.top_p is not None:
                request_args["top_p"] = self.top_p
            if self.presence_penalty is not None:
                request_args["presence_penalty"] = self.presence_penalty
            # Respect no_json_mode for providers that do not support response_format.
            use_json = kwargs.get("json_mode", not self.no_json_mode)
            if use_json:
                request_args["response_format"] = {"type": "json_object"}
            if self.extra_body:
                request_args["extra_body"] = self.extra_body

            try:
                stream = await self.client.chat.completions.create(**request_args)
            except openai.BadRequestError as e:
                # Some local OpenAI-compatible servers reject response_format.
                err_str = str(e).lower()
                if (
                    "response_format" in request_args
                    and ("response_format" in err_str or "grammar" in err_str or "json" in err_str)
                ):
                    logger.warning(
                        "Model %s rejected response_format; retrying without json mode",
                        self.model,
                    )
                    request_args.pop("response_format", None)
                    # Sticky disable: avoid paying one guaranteed 400 on every future call.
                    self.no_json_mode = True
                    stream = await self.client.chat.completions.create(**request_args)
                else:
                    raise LLMError(str(e), model=self.model, retryable=False) from e
            except openai.RateLimitError as e:
                retry_after = 0.0
                if hasattr(e, "response") and e.response is not None:
                    retry_after = float(e.response.headers.get("retry-after", 2))
                raise RateLimitError(
                    str(e), retry_after=retry_after, model=self.model
                ) from e
            except openai.APIError as e:
                retryable = getattr(e, "status_code", 0) in (500, 502, 503, 529)
                raise LLMError(str(e), model=self.model, retryable=retryable) from e

            # Collect streamed chunks
            chunks: list[str] = []
            finish_reason = None
            usage = None
            rate_headers = {}

            try:
                async for chunk in stream:
                    # Extract rate limit headers from first chunk's response
                    if not rate_headers and hasattr(chunk, "_headers"):
                        for key in ("x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens"):
                            val = chunk._headers.get(key)
                            if val:
                                rate_headers[key] = val

                    # Usage arrives in the final chunk (stream_options.include_usage)
                    if chunk.usage:
                        usage = chunk.usage

                    if chunk.choices:
                        delta = chunk.choices[0].delta
                        if delta and delta.content:
                            chunks.append(delta.content)
                        if chunk.choices[0].finish_reason:
                            finish_reason = chunk.choices[0].finish_reason
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ReadTimeout, httpx.ConnectTimeout) as e:
                raise LLMError(
                    f"Stream interrupted: {e}", model=self.model, retryable=True
                ) from e

            duration_ms = int((time.monotonic() - start) * 1000)
            raw_text = "".join(chunks)
            truncated = finish_reason == "length"

            if truncated:
                logger.warning(
                    "Output truncated (hit max_tokens=%d), finish_reason='length'",
                    kwargs.get("max_tokens", self.max_tokens),
                )

            # Extract DeepSeek prefix cache info from usage
            cache_hit_tokens = 0
            cache_miss_tokens = 0
            if usage:
                cache_hit_tokens = getattr(usage, "prompt_cache_hit_tokens", 0)
                cache_miss_tokens = getattr(usage, "prompt_cache_miss_tokens", 0)

            # no_json_mode providers: still attempt JSON parse (prompt asks for JSON),
            # only fall back to raw text if parsing truly fails.
            if not use_json:
                parsed = _parse_json_response(raw_text)
                if parsed is not None and isinstance(parsed, dict):
                    # Successfully extracted JSON — use structured fields
                    return TranslationResult(
                        title=parsed.get("title", ""),
                        body=parsed.get("body", ""),
                        summary=parsed.get("summary", ""),
                        raw_response=raw_text,
                        tokens_input=usage.prompt_tokens if usage else 0,
                        tokens_output=usage.completion_tokens if usage else 0,
                        model=self.model,
                        duration_ms=duration_ms,
                        rate_limit_headers=rate_headers,
                        cache_hit_tokens=cache_hit_tokens,
                        cache_miss_tokens=cache_miss_tokens,
                        truncated=truncated,
                    )
                # JSON parse failed — fall back to raw text
                return TranslationResult(
                    title="",
                    body=raw_text.strip(),
                    summary="",
                    raw_response=raw_text,
                    tokens_input=usage.prompt_tokens if usage else 0,
                    tokens_output=usage.completion_tokens if usage else 0,
                    model=self.model,
                    duration_ms=duration_ms,
                    rate_limit_headers=rate_headers,
                    cache_hit_tokens=cache_hit_tokens,
                    cache_miss_tokens=cache_miss_tokens,
                    truncated=truncated,
                )

            # Parse JSON response with defensive handling
            parsed = _parse_json_response(raw_text)

            if parsed is None:
                if attempt < max_retries:
                    logger.warning(
                        "JSON parse failed (attempt %d/%d), retrying. Raw: %s",
                        attempt + 1, max_retries + 1, raw_text[:200],
                    )
                    continue
                else:
                    salvaged_body, salvaged_summary, changed, mode = unwrap_json_like_translation(raw_text)
                    if changed and salvaged_body:
                        logger.warning(
                            "JSON parse failed after %d retries; recovered body via %s",
                            max_retries + 1,
                            mode,
                        )
                        return TranslationResult(
                            title="",
                            body=salvaged_body,
                            summary=salvaged_summary,
                            raw_response=raw_text,
                            tokens_input=usage.prompt_tokens if usage else 0,
                            tokens_output=usage.completion_tokens if usage else 0,
                            model=self.model,
                            duration_ms=duration_ms,
                            rate_limit_headers=rate_headers,
                            cache_hit_tokens=cache_hit_tokens,
                            cache_miss_tokens=cache_miss_tokens,
                            truncated=truncated,
                        )

                    logger.error("JSON parse failed after %d retries, using raw text", max_retries + 1)
                    return TranslationResult(
                        title="",
                        body=raw_text,
                        summary="",
                        raw_response=raw_text,
                        tokens_input=usage.prompt_tokens if usage else 0,
                        tokens_output=usage.completion_tokens if usage else 0,
                        model=self.model,
                        duration_ms=duration_ms,
                        rate_limit_headers=rate_headers,
                        cache_hit_tokens=cache_hit_tokens,
                        cache_miss_tokens=cache_miss_tokens,
                        truncated=truncated,
                    )

            # Successfully parsed — if model returned a list (e.g. extraction/review JSON arrays),
            # fall back to raw text so callers can handle the list themselves.
            if not isinstance(parsed, dict):
                return TranslationResult(
                    title="",
                    body=raw_text.strip(),
                    summary="",
                    raw_response=raw_text,
                    tokens_input=usage.prompt_tokens if usage else 0,
                    tokens_output=usage.completion_tokens if usage else 0,
                    model=self.model,
                    duration_ms=duration_ms,
                    rate_limit_headers=rate_headers,
                    cache_hit_tokens=cache_hit_tokens,
                    cache_miss_tokens=cache_miss_tokens,
                    truncated=truncated,
                )
            return TranslationResult(
                title=parsed.get("title", ""),
                body=parsed.get("body", ""),
                summary=parsed.get("summary", ""),
                raw_response=raw_text,
                tokens_input=usage.prompt_tokens if usage else 0,
                tokens_output=usage.completion_tokens if usage else 0,
                model=self.model,
                duration_ms=duration_ms,
                rate_limit_headers=rate_headers,
                cache_hit_tokens=cache_hit_tokens,
                cache_miss_tokens=cache_miss_tokens,
                truncated=truncated,
            )

        # Should never reach here
        raise LLMError("Unreachable code in translate()", model=self.model, retryable=False)

    async def extract_terms(self, messages: list[dict[str, str]], **kwargs) -> ExtractionResult:
        """Send extraction prompt via streaming and parse the term list.

        Uses streaming to detect truncation (finish_reason == "length") which
        indicates the model hit max_tokens before completing its response.
        """
        extraction_temp = kwargs.get("temperature", 0.1)
        # Provider-level temperature override takes precedence over global stage temp
        if self.temperature != 0.3:  # 0.3 is the constructor default (unset)
            extraction_temp = self.temperature
        request_args = {
            "model": self.model,
            "messages": messages,
            "temperature": extraction_temp,
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        # Respect no_json_mode flag; per-call json_mode kwarg overrides instance default
        use_json = kwargs.get("json_mode", not self.no_json_mode)
        if use_json:
            request_args["response_format"] = {"type": "json_object"}
        if self.extra_body:
            request_args["extra_body"] = self.extra_body

        try:
            stream = await self.client.chat.completions.create(**request_args)
        except openai.BadRequestError as e:
            err_str = str(e).lower()
            json_mode_error = "response_format" in request_args and (
                "response_format" in err_str
                or "grammar" in err_str
                or "json" in err_str
            )
            if json_mode_error:
                logger.warning(
                    "Model %s rejected json mode for extraction; retrying without it",
                    self.model,
                )
                request_args.pop("response_format", None)
                # Sticky disable: avoid repeated json_mode 400s for this provider/model.
                self.no_json_mode = True
                use_json = False  # actual request went out without json mode
                stream = await self.client.chat.completions.create(**request_args)
            else:
                raise LLMError(str(e), model=self.model, retryable=False) from e
        except openai.RateLimitError as e:
            retry_after = 0.0
            if hasattr(e, "response") and e.response is not None:
                retry_after = float(e.response.headers.get("retry-after", 2))
            raise RateLimitError(str(e), retry_after=retry_after, model=self.model) from e
        except openai.APIError as e:
            raise LLMError(str(e), model=self.model, retryable=True) from e

        # Collect streamed chunks
        chunks: list[str] = []
        finish_reason = None
        usage = None

        try:
            async for chunk in stream:
                if chunk.usage:
                    usage = chunk.usage
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        chunks.append(delta.content)
                    if chunk.choices[0].finish_reason:
                        finish_reason = chunk.choices[0].finish_reason
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ReadTimeout, httpx.ConnectTimeout) as e:
            raise LLMError(
                f"Stream interrupted: {e}", model=self.model, retryable=True
            ) from e

        raw_text = "".join(chunks)
        truncated = finish_reason == "length"

        if truncated:
            logger.warning(
                "Extraction output truncated (hit max_tokens=%d), finish_reason='length'",
                kwargs.get("max_tokens", self.max_tokens),
            )

        # Mode-aware parsing: JSON-mode models return guaranteed JSON objects,
        # raw-string models need aggressive multi-strategy parsing.
        terms: list[dict] = []
        if use_json:
            # JSON mode: API guarantees valid JSON object response.
            # The prompt asks for a bare array [...] but json_object forces {...},
            # so the model wraps the array in an object key.
            parsed = _parse_json_response(raw_text)
            if parsed is not None:
                terms = _unwrap_term_list(parsed)
                if not terms and isinstance(parsed, dict) and (
                    "source" in parsed or "name" in parsed
                ):
                    logger.warning(
                        "JSON-mode %s returned single-term object "
                        "(prompt/json_object conflict)",
                        self.model,
                    )
                    terms = [parsed]
            if not terms:
                logger.warning(
                    "JSON-mode extraction from %s yielded 0 terms "
                    "(raw len=%d): %s",
                    self.model, len(raw_text), raw_text[:300],
                )
        else:
            # Raw string mode: step-flash and similar models output free-form text
            terms = _parse_raw_terms(raw_text)
            if not terms:
                logger.warning(
                    "Raw-mode extraction from %s yielded 0 terms "
                    "(raw len=%d): %s",
                    self.model, len(raw_text), raw_text[:300],
                )

        return ExtractionResult(
            terms=terms,
            raw_response=raw_text,
            tokens_input=usage.prompt_tokens if usage else 0,
            tokens_output=usage.completion_tokens if usage else 0,
            model=self.model,
            truncated=truncated,
        )

    async def health_check(self) -> bool:
        """Verify the API is reachable with a minimal request."""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=5,
            )
            return bool(response.choices)
        except Exception as e:
            logger.error("Health check failed for %s: %s", self.model, e)
            return False
