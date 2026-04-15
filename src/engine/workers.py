"""Translation worker — processes individual chapters through the pipeline.

Flow per chapter:
1. Load glossary entries relevant to this chapter
2. Build prompt (system + glossary + context + source)
3. Acquire rate limit
4. Call LLM API
5. Parse response, store translation + summary
6. Emit events for UI
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import select

if TYPE_CHECKING:
    from src.modules.glossary.genre_profiles import GenreProfile
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.circuit_breaker import ProviderCircuitBreaker
from src.core.config import APIProviderConfig
from src.core.events import CHAPTER_TRANSLATED, PIPELINE_ERROR, bus
from src.core.exceptions import LLMError, RateLimitError
from src.core.models import Chapter, ChapterStatus, GlossaryEntry, TranslationHistory
from src.engine.rate_limit import DualRateLimiter
from src.modules.glossary.prompt_builder import (
    CJKFragment,
    build_cleanup_prompt,
    build_extraction_prompt,
    build_extraction_refine_prompt,
    build_refine_prompt,
    build_scan_ctx_prompt,
    build_translation_prompt,
)
from src.modules.glossary.scanner import GlossaryScanner, build_stable_glossary, estimate_tokens
from src.modules.llm.base import AbstractLLM, ExtractionResult
from src.modules.postprocess.title_tools import choose_display_number

logger = logging.getLogger(__name__)

# Provider pricing (USD per token)
# DeepSeek
PRICE_DEEPSEEK_INPUT_MISS = 0.28 / 1_000_000     # $0.28/M tokens (cache miss)
PRICE_DEEPSEEK_INPUT_HIT = 0.028 / 1_000_000      # $0.028/M tokens (cache hit, 90% discount)
PRICE_DEEPSEEK_OUTPUT = 0.42 / 1_000_000           # $0.42/M tokens
# Qwen (Alibaba DashScope) — flat rate, no cache tiers
PRICE_QWEN_INPUT = 0.22 / 1_000_000               # $0.22/M tokens
PRICE_QWEN_OUTPUT = 0.22 / 1_000_000              # $0.22/M tokens


def _is_deepseek_model(model: str) -> bool:
    """Check if model string is a DeepSeek variant."""
    return "deepseek" in model.lower()


def _is_qwen_model(model: str) -> bool:
    """Check if model string is a Qwen variant."""
    return "qwen" in model.lower()


def compute_cost(
    cache_hit_tokens: int, cache_miss_tokens: int, output_tokens: int,
    model: str = "",
) -> float:
    """Compute USD cost for a single API call. Provider-aware pricing.

    Returns $0.00 for unknown/free providers (NIM, LongCat, etc.).
    """
    if model and _is_deepseek_model(model):
        return (
            cache_hit_tokens * PRICE_DEEPSEEK_INPUT_HIT
            + cache_miss_tokens * PRICE_DEEPSEEK_INPUT_MISS
            + output_tokens * PRICE_DEEPSEEK_OUTPUT
        )
    if model and _is_qwen_model(model):
        total_input = cache_hit_tokens + cache_miss_tokens
        return (
            total_input * PRICE_QWEN_INPUT
            + output_tokens * PRICE_QWEN_OUTPUT
        )
    # Legacy fallback: if no model specified, use DeepSeek pricing for backward compat
    if not model:
        return (
            cache_hit_tokens * PRICE_DEEPSEEK_INPUT_HIT
            + cache_miss_tokens * PRICE_DEEPSEEK_INPUT_MISS
            + output_tokens * PRICE_DEEPSEEK_OUTPUT
        )
    # Free/unknown provider
    return 0.0


def extract_cjk_fragments(
    chapter_id: int,
    chapter_number: int,
    text: str,
    field_name: str,
    context_chars: int = 30,
) -> list[CJKFragment]:
    """Extract CJK fragments with local context from a translated text field."""
    if not text:
        return []

    fragments: list[CJKFragment] = []
    for match in TranslationWorker._CJK_WORD_RE.finditer(text):
        start, end = match.span()
        fragments.append(
            CJKFragment(
                chapter_id=chapter_id,
                chapter_number=chapter_number,
                fragment=match.group(0),
                context_before=text[max(0, start - context_chars):start],
                context_after=text[end:min(len(text), end + context_chars)],
                field=field_name,
                position=start,
            )
        )
    return fragments


_SENTENCE_END_CHARS = frozenset("。！？!?；;\n\r")


def _sentence_spans(text: str) -> list[tuple[int, int, str]]:
    """Split text into sentence spans based on sentence-ending punctuation."""
    if not text:
        return []
    spans: list[tuple[int, int, str]] = []
    start = 0
    for idx, ch in enumerate(text):
        if ch not in _SENTENCE_END_CHARS:
            continue
        end = idx + 1
        chunk = text[start:end].strip()
        if not chunk:
            start = end
            continue
        spans.append((start, end, chunk))
        start = end

    if start < len(text):
        chunk = text[start:].strip()
        if chunk:
            spans.append((start, len(text), chunk))
    return spans


def extract_cjk_fragments_sentence_window(
    chapter_id: int,
    chapter_number: int,
    text: str,
    field_name: str,
    window_sentences: int = 3,
) -> list[CJKFragment]:
    """Extract CJK fragments with sentence-window context (Strategy C).

    Provides N sentences before/after each fragment for richer LLM context.
    Falls back to char-based extraction if no sentence boundaries found.
    """
    if not text:
        return []

    spans = _sentence_spans(text)
    if not spans:
        return extract_cjk_fragments(
            chapter_id=chapter_id,
            chapter_number=chapter_number,
            text=text,
            field_name=field_name,
            context_chars=60,
        )

    fragments: list[CJKFragment] = []
    sent_idx = 0
    for match in TranslationWorker._CJK_WORD_RE.finditer(text):
        start, end = match.span()
        while sent_idx + 1 < len(spans) and start >= spans[sent_idx][1]:
            sent_idx += 1

        sent_start, sent_end, _sent_chunk = spans[sent_idx]
        before_start = max(0, sent_idx - window_sentences)
        before_sents = " ".join(chunk for _, _, chunk in spans[before_start:sent_idx]).strip()
        before_local = text[sent_start:start].strip()

        after_end = min(len(spans), sent_idx + 1 + window_sentences)
        after_sents = " ".join(chunk for _, _, chunk in spans[sent_idx + 1:after_end]).strip()
        after_local = text[end:sent_end].strip()

        before = " ".join(part for part in (before_sents, before_local) if part).strip()
        after = " ".join(part for part in (after_local, after_sents) if part).strip()

        fragments.append(
            CJKFragment(
                chapter_id=chapter_id,
                chapter_number=chapter_number,
                fragment=match.group(0),
                context_before=before,
                context_after=after,
                field=field_name,
                position=start,
            )
        )

    return fragments


@dataclass
class CJKSentence:
    """A sentence containing one or more CJK fragments, with position info."""

    chapter_id: int
    chapter_number: int
    sentence: str  # full sentence text (with CJK still in it)
    field: str  # "body" or "summary"
    position: int  # byte offset of sentence start in the field text
    end: int  # byte offset of sentence end


def extract_cjk_sentences(
    chapter_id: int,
    chapter_number: int,
    text: str,
    field_name: str,
) -> list[CJKSentence]:
    """Extract sentences that contain CJK characters, with positions.

    Uses sentence boundary detection to find complete sentences, then
    filters to only those containing CJK characters.
    """
    if not text:
        return []

    spans = _sentence_spans(text)
    if not spans:
        # No sentence boundaries — treat entire text as one sentence
        if TranslationWorker._CJK_WORD_RE.search(text):
            return [CJKSentence(
                chapter_id=chapter_id,
                chapter_number=chapter_number,
                sentence=text,
                field=field_name,
                position=0,
                end=len(text),
            )]
        return []

    sentences: list[CJKSentence] = []
    for start, end, _chunk in spans:
        raw = text[start:end]
        if TranslationWorker._CJK_WORD_RE.search(raw):
            sentences.append(CJKSentence(
                chapter_id=chapter_id,
                chapter_number=chapter_number,
                sentence=raw,
                field=field_name,
                position=start,
                end=end,
            ))
    return sentences


class TranslationWorker:
    """Processes chapters from the translate queue."""
    _CJK_CHAR_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]")
    _CJK_WORD_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]+")
    _PREVIOUS_SUMMARY_MAX_TOKENS = 800
    _ARC_SUMMARY_MAX_TOKENS = 1200

    CASCADE_TIMEOUT = 300.0  # backstop only — translation awaits naturally; httpx enforces provider timeout

    def __init__(
        self,
        worker_id: int,
        llm: AbstractLLM,
        rate_limiter: DualRateLimiter,
        session_factory: async_sessionmaker[AsyncSession],
        glossary_scanner: GlossaryScanner,
        glossary_token_budget: int = 800,
        max_source_tokens: int = 3500,
        retry_max: int = 3,
        retry_delay: float = 5.0,
        examples: list[tuple[str, str] | tuple[str, str, str]] | None = None,
        refine_enabled: bool = False,
        refine_temperature: float = 0.5,
        defer_api_cleanup: bool = False,
        defer_glossary_version_bump: bool = False,
        cleanup_timeout: float = 60.0,
        chunk_overlap_paragraphs: int = 0,
        max_context_tokens: int = 64000,
        cleanup_llm: AbstractLLM | None = None,
        refine_llm: AbstractLLM | None = None,
        novel_metadata: str = "",
        genre_profile: "GenreProfile | None" = None,
        # Tiered cascade params (replaces single-provider routing)
        translation_tiers: list[list[str]] | None = None,
        circuit_breaker: ProviderCircuitBreaker | None = None,
        api_config: dict[str, APIProviderConfig] | None = None,
        llm_factory: Callable[[str], AbstractLLM] | None = None,
        rl_factory: Callable[[str], DualRateLimiter] | None = None,
    ):
        self.worker_id = worker_id
        self.llm = llm
        self.rate_limiter = rate_limiter
        self.session_factory = session_factory
        self.scanner = glossary_scanner
        self.glossary_token_budget = glossary_token_budget
        self.max_source_tokens = max_source_tokens
        self.retry_max = retry_max
        self.retry_delay = retry_delay
        self.examples = examples or []
        self.refine_enabled = refine_enabled
        self.refine_temperature = refine_temperature
        self.defer_api_cleanup = defer_api_cleanup
        self.defer_glossary_version_bump = defer_glossary_version_bump
        self.cleanup_timeout = cleanup_timeout
        self.chunk_overlap_paragraphs = chunk_overlap_paragraphs
        self.max_context_tokens = max_context_tokens
        self.cleanup_llm = cleanup_llm or llm
        self.refine_llm = refine_llm or llm
        self.novel_metadata = novel_metadata
        self.genre_profile = genre_profile
        # Tiered cascade
        self.translation_tiers: list[list[str]] = translation_tiers or []
        self.circuit_breaker = circuit_breaker
        self.api_config = api_config or {}
        self._llm_factory = llm_factory
        self._rl_factory = rl_factory
        self._llm_cache: dict[str, AbstractLLM] = {}
        self._rl_cache: dict[str, DualRateLimiter] = {}
        # Glossary cache
        self._glossary_cache: list[GlossaryEntry] = []
        self._glossary_version: int = -1
        self._stable_glossary_text: str = ""

    async def _load_glossary(self, session: AsyncSession, novel_id: int) -> list[GlossaryEntry]:
        """Load glossary with caching — only reloads when version changes."""
        from src.core.models import Novel

        novel = await session.get(Novel, novel_id)
        current_version = novel.glossary_version if novel else 0

        if current_version != self._glossary_version:
            result = await session.execute(
                select(GlossaryEntry).where(GlossaryEntry.novel_id == novel_id)
            )
            self._glossary_cache = list(result.scalars().all())
            self._glossary_version = current_version
            # Load full source corpus for frequency-ranked stable glossary
            corpus_result = await session.execute(
                select(Chapter.raw_content).where(
                    Chapter.novel_id == novel_id,
                    Chapter.raw_content != "",
                )
            )
            corpus_text = "".join(r for r in corpus_result.scalars() if r)
            # Build stable glossary prefix (half the budget) for cache optimization
            stable_budget = self.glossary_token_budget // 2
            self._stable_glossary_text = build_stable_glossary(
                self._glossary_cache, stable_budget, corpus_text=corpus_text
            )
            logger.debug(
                "Worker %d: reloaded glossary v%d (%d entries, stable prefix %d tokens)",
                self.worker_id, current_version, len(self._glossary_cache),
                estimate_tokens(self._stable_glossary_text),
            )

        return self._glossary_cache

    # Delimiters for marking overlap sections in split chunks
    OVERLAP_START = "[CONTEXT FROM PREVIOUS CHUNK — already translated, for continuity only]"
    OVERLAP_END = "[BEGIN NEW CONTENT]"

    @staticmethod
    def _split_oversized_paragraph(paragraph: str, max_tokens: int) -> list[str]:
        """Hard-split one oversized paragraph into <= max_tokens chunks."""
        if not paragraph:
            return [paragraph]
        if max_tokens <= 0:
            return [paragraph]
        if estimate_tokens(paragraph) <= max_tokens:
            return [paragraph]

        # Prefer sentence boundaries first.
        sentence_chunks = [seg for seg in re.split(r"(?<=[。！？!?；;])", paragraph) if seg]
        if len(sentence_chunks) <= 1:
            # No useful punctuation boundaries; force fixed-size character chunks.
            chunk_chars = max(120, max_tokens)
            return [paragraph[i:i + chunk_chars] for i in range(0, len(paragraph), chunk_chars)]

        packed: list[str] = []
        current = ""
        for sentence in sentence_chunks:
            candidate = current + sentence
            if current and estimate_tokens(candidate) > max_tokens:
                packed.append(current)
                current = sentence
            else:
                current = candidate

            # If a single sentence is still too large, split it further.
            if estimate_tokens(current) > max_tokens:
                chunk_chars = max(120, max_tokens)
                packed.extend(
                    current[i:i + chunk_chars]
                    for i in range(0, len(current), chunk_chars)
                )
                current = ""

        if current:
            packed.append(current)

        return packed or [paragraph]

    @staticmethod
    def _split_chapter(text: str, max_tokens: int, overlap_paragraphs: int = 0) -> list[str]:
        """Split a long chapter into parts at paragraph boundaries.

        When overlap_paragraphs > 0, each part after the first will be prefixed
        with the last N paragraphs from the previous part, wrapped in delimiters.
        """
        if max_tokens <= 0:
            return [text]

        paragraphs = text.split("\n")
        # Expand huge paragraphs first so each unit can fit under max_tokens.
        units: list[str] = []
        for para in paragraphs:
            para_tokens = estimate_tokens(para)
            if para_tokens <= max_tokens:
                units.append(para)
            else:
                units.extend(TranslationWorker._split_oversized_paragraph(para, max_tokens))

        raw_parts: list[list[str]] = []
        current: list[str] = []
        current_tokens = 0

        for para in units:
            para_tokens = estimate_tokens(para)
            if current and current_tokens + para_tokens > max_tokens:
                raw_parts.append(current)
                current = [para]
                current_tokens = para_tokens
            else:
                current.append(para)
                current_tokens += para_tokens

        if current:
            raw_parts.append(current)

        if not raw_parts:
            return [text]

        # Apply overlap: prefix each part (after the first) with trailing paragraphs from previous
        parts: list[str] = ["\n".join(raw_parts[0])]
        for i in range(1, len(raw_parts)):
            if overlap_paragraphs > 0:
                overlap = raw_parts[i - 1][-overlap_paragraphs:]
                overlap_text = "\n".join(overlap)
                new_text = "\n".join(raw_parts[i])
                parts.append(
                    f"{TranslationWorker.OVERLAP_START}\n{overlap_text}\n"
                    f"{TranslationWorker.OVERLAP_END}\n{new_text}"
                )
            else:
                parts.append("\n".join(raw_parts[i]))

        return parts

    @staticmethod
    def _strip_overlap(text: str) -> str:
        """Remove overlap sections from translated output before assembly."""
        end_marker = TranslationWorker.OVERLAP_END
        idx = text.find(end_marker)
        if idx >= 0:
            # Strip everything before and including the end marker line
            after = text[idx + len(end_marker):]
            return after.lstrip("\n")
        return text

    @staticmethod
    def _trim_context_text(text: str, token_budget: int) -> str:
        """Trim context text to a conservative approximate token budget."""
        if not text or token_budget <= 0:
            return ""
        if estimate_tokens(text) <= token_budget:
            return text

        total_tokens = max(1, estimate_tokens(text))
        char_budget = max(120, int(len(text) * (token_budget / total_tokens)))
        trimmed = text[:char_budget]
        while trimmed and estimate_tokens(trimmed) > token_budget:
            char_budget = max(1, int(char_budget * 0.9))
            trimmed = text[:char_budget]
        return trimmed.strip()

    @classmethod
    def _count_cjk_chars(cls, text: str) -> int:
        return len(cls._CJK_CHAR_RE.findall(text or ""))

    @classmethod
    def _contains_cjk(cls, text: str) -> bool:
        return bool(cls._CJK_CHAR_RE.search(text or ""))

    @classmethod
    def _cjk_samples(cls, text: str, limit: int = 5) -> list[str]:
        if not text:
            return []
        return cls._CJK_WORD_RE.findall(text)[:limit]

    # Common Chinese grammatical suffixes that attach directly to terms.
    _CJK_SUFFIXES: dict[str, str] = {
        "的": "'s ",   # possessive
        "了": "",      # perfective aspect
        "在": "",      # progressive/locative
        "中": "",      # progressive/middle
        "是": "",      # copula
        "们": "",      # plural (handled by English context)
        "与": "",      # and (formal)
        "和": "",      # and
        "也": "",      # also
        "都": "",      # all/both
        "又": "",      # again
        "就": "",      # then/just
        "却": "",      # but/yet
        "之": "'s ",   # possessive (literary)
    }

    @classmethod
    def _glossary_replace_cjk(
        cls,
        text: str,
        glossary: list[GlossaryEntry],
    ) -> tuple[str, int]:
        """Replace known CJK glossary terms in text using source, aliases, and suffixed forms."""
        if not text or not glossary:
            return text, 0
        # Fast path: when no Han chars exist, glossary CJK replacement is unnecessary.
        if not cls._contains_cjk(text):
            return text, 0

        replacements: dict[str, str] = {}

        def add_mapping(source: str, target: str) -> None:
            source_clean = (source or "").strip()
            target_clean = (target or "").strip()
            if not source_clean or not target_clean:
                return
            if not cls._contains_cjk(source_clean):
                return
            # Keep first mapping if duplicate keys exist.
            replacements.setdefault(source_clean, target_clean)

        for entry in glossary:
            add_mapping(entry.source_term, entry.target_term)

            if isinstance(entry.aliases, list):
                for alias in entry.aliases:
                    if isinstance(alias, str):
                        add_mapping(alias, entry.target_term)
            elif isinstance(entry.aliases, dict):
                for key, value in entry.aliases.items():
                    if isinstance(key, str):
                        add_mapping(key, entry.target_term)
                    if isinstance(value, str):
                        add_mapping(value, entry.target_term)

        if not replacements:
            return text, 0

        # Expand with suffixed forms: "林动的" -> "Lin Dong's "
        suffixed: dict[str, str] = {}
        for source_term, target_term in replacements.items():
            for suffix, eng_suffix in cls._CJK_SUFFIXES.items():
                suffixed_key = source_term + suffix
                if suffixed_key not in replacements:
                    suffixed.setdefault(suffixed_key, target_term + eng_suffix)
        replacements.update(suffixed)

        replaced_text = text
        replacement_count = 0
        # Greedy longest-first replacement avoids partial-term collisions.
        for source_term in sorted(replacements.keys(), key=len, reverse=True):
            occurrences = replaced_text.count(source_term)
            if occurrences > 0:
                replaced_text = replaced_text.replace(source_term, replacements[source_term])
                replacement_count += occurrences

        return replaced_text, replacement_count

    def _get_llm(self, provider_name: str) -> AbstractLLM:
        """Get or create LLM for a provider (cascade mode)."""
        if provider_name not in self._llm_cache:
            if self._llm_factory:
                self._llm_cache[provider_name] = self._llm_factory(provider_name)
            else:
                raise ValueError(f"No LLM factory for provider: {provider_name}")
        return self._llm_cache[provider_name]

    def _get_rl(self, provider_name: str) -> DualRateLimiter:
        """Get or create rate limiter for a provider (cascade mode)."""
        if provider_name not in self._rl_cache:
            if self._rl_factory:
                self._rl_cache[provider_name] = self._rl_factory(provider_name)
            else:
                return self.rate_limiter  # fallback
        return self._rl_cache[provider_name]

    async def _translate_one(
        self,
        messages: list[dict[str, str]],
        estimated_tokens: int,
        chapter_number: int,
        temperature: float | None = None,
        llm_override: AbstractLLM | None = None,
        start_index: int = 0,
    ):
        """Send one LLM request with retries. Returns TranslationResult or None.

        When translation_tiers is configured and no llm_override is specified,
        dispatches to _translate_with_cascade for multi-provider failover.
        Otherwise falls back to single-provider retry loop.
        """
        # Cascade mode: use tiered failover (unless an explicit override is given)
        if self.translation_tiers and not llm_override:
            return await self._translate_with_cascade(
                messages, estimated_tokens, chapter_number,
                temperature=temperature, start_index=start_index,
            )

        # Single-provider mode (original behavior, also used for cleanup/refine overrides)
        llm = llm_override or self.llm
        for attempt in range(self.retry_max + 1):
            try:
                await self.rate_limiter.acquire(estimated_tokens)
                if temperature is None:
                    result = await llm.translate(messages)
                else:
                    result = await llm.translate(messages, temperature=temperature)

                if result.rate_limit_headers:
                    self.rate_limiter.update_from_headers(result.rate_limit_headers)
                actual = result.tokens_input + result.tokens_output
                self.rate_limiter.report_actual_usage(actual, estimated_tokens)
                return result

            except RateLimitError as e:
                wait = max(e.retry_after, self.retry_delay * (2 ** attempt))
                logger.warning(
                    "Worker %d: rate limited on ch %d, waiting %.1fs (attempt %d/%d)",
                    self.worker_id, chapter_number, wait, attempt + 1, self.retry_max,
                )
                await asyncio.sleep(wait)

            except LLMError as e:
                if e.retryable and attempt < self.retry_max:
                    wait = self.retry_delay * (2 ** attempt)
                    logger.warning(
                        "Worker %d: retryable error on ch %d: %s (attempt %d/%d)",
                        self.worker_id, chapter_number, e, attempt + 1, self.retry_max,
                    )
                    await asyncio.sleep(wait)
                else:
                    raise
        return None

    def _trip_if_alternatives_exist(self, provider_name: str, available: set[str]) -> None:
        """Trip circuit breaker only if other providers remain — avoids killing the last provider."""
        if not self.circuit_breaker:
            return
        all_providers = [p for tier in self.translation_tiers for p in tier if p in available]
        alternatives = [
            p for p in all_providers
            if p != provider_name and self.circuit_breaker.is_available(p)
        ]
        if alternatives:
            self.circuit_breaker.trip(provider_name)
        else:
            logger.warning(
                "Skipping circuit breaker trip for %s — no alternative providers available",
                provider_name,
            )

    async def _translate_with_cascade(
        self,
        messages: list[dict[str, str]],
        estimated_tokens: int,
        chapter_number: int,
        temperature: float | None = None,
        start_index: int = 0,
    ):
        """Try translation across tiered providers with failover.

        Mirrors ExtractionWorker._call_with_tiered_cascade but calls
        llm.translate() instead of llm.extract_terms(). Iterates tiers
        in order; within each tier, round-robins using start_index.
        On timeout/error, trips the provider's circuit breaker and tries
        the next. Only moves to the next tier when the current tier is
        fully exhausted.
        """
        tried: list[str] = []
        available = set(self.api_config.keys())

        for tier in self.translation_tiers:
            # Filter to available providers in this tier
            if self.circuit_breaker:
                tier_available = [
                    p for p in tier
                    if p in available and self.circuit_breaker.is_available(p)
                ]
            else:
                tier_available = [p for p in tier if p in available]

            if not tier_available:
                continue

            # Round-robin within tier using start_index
            n = len(tier_available)
            offset = start_index % n
            rotated = tier_available[offset:] + tier_available[:offset]

            for provider_name in rotated:
                tried.append(provider_name)
                llm = self._get_llm(provider_name)
                rl = self._get_rl(provider_name)

                try:
                    await rl.acquire(estimated_tokens)
                    if temperature is None:
                        result = await llm.translate(messages)
                    else:
                        result = await llm.translate(messages, temperature=temperature)

                    if result.rate_limit_headers:
                        rl.update_from_headers(result.rate_limit_headers)
                    actual = result.tokens_input + result.tokens_output
                    rl.report_actual_usage(actual, estimated_tokens)

                    logger.info(
                        "Worker %d: ch %d translated via %s/%s (%d in / %d out tokens)",
                        self.worker_id, chapter_number,
                        provider_name, result.model or "unknown",
                        result.tokens_input, result.tokens_output,
                    )
                    return result

                except (RateLimitError, LLMError) as e:
                    logger.warning(
                        "Worker %d: ch %d failed on %s: %s, trying next provider",
                        self.worker_id, chapter_number, provider_name, e,
                    )
                    self._trip_if_alternatives_exist(provider_name, available)

        logger.error(
            "Worker %d: ch %d translation failed — all providers exhausted (tried: %s)",
            self.worker_id, chapter_number, ", ".join(tried),
        )
        return None

    async def _english_cleanup_pass(
        self,
        chapter: Chapter,
        draft_body: str,
    ):
        """DEPRECATED: legacy API cleanup pass (inactive in process_chapter)."""
        cleanup_prompt = build_cleanup_prompt(
            source_text=chapter.raw_content,
            draft_body=draft_body,
            chapter_number=chapter.chapter_number,
        )

        return await self._translate_one(
            cleanup_prompt.messages,
            cleanup_prompt.estimated_tokens,
            chapter.chapter_number,
            temperature=self.refine_temperature,
            llm_override=self.cleanup_llm,
        )

    async def process_chapter(
        self,
        chapter_id: int,
        novel_id: int,
        previous_summary: str = "",
        arc_summary: str = "",
        arc_coverage: str = "",
    ) -> str:
        """Translate a single chapter. Returns the chapter's pre-generated summary."""
        previous_summary = self._trim_context_text(
            previous_summary,
            self._PREVIOUS_SUMMARY_MAX_TOKENS,
        )
        arc_summary = self._trim_context_text(
            arc_summary,
            self._ARC_SUMMARY_MAX_TOKENS,
        )

        async with self.session_factory() as session:
            chapter = await session.get(Chapter, chapter_id)
            if not chapter or not chapter.raw_content:
                logger.warning("Worker %d: chapter %d has no content, skipping", self.worker_id, chapter_id)
                return previous_summary

            chapter.status = ChapterStatus.TRANSLATING
            await session.commit()

            # Cached glossary load
            glossary = await self._load_glossary(session, novel_id)

            # Chapter-specific glossary uses remaining budget after stable prefix
            chapter_glossary_budget = self.glossary_token_budget - estimate_tokens(self._stable_glossary_text)
            chapter_glossary_budget = max(chapter_glossary_budget, self.glossary_token_budget // 4)
            glossary_block = self.scanner.scan(
                source_text=chapter.raw_content,
                glossary=glossary,
                token_budget=chapter_glossary_budget,
                current_chapter=chapter.chapter_number,
            )

            # Check if chapter needs splitting
            source_tokens = estimate_tokens(chapter.raw_content)
            parts = (
                self._split_chapter(
                    chapter.raw_content,
                    self.max_source_tokens,
                    overlap_paragraphs=self.chunk_overlap_paragraphs,
                )
                if source_tokens > self.max_source_tokens
                else [chapter.raw_content]
            )

            if len(parts) > 1:
                logger.info(
                    "Worker %d: ch %d is %d tokens, splitting into %d parts",
                    self.worker_id, chapter.chapter_number, source_tokens, len(parts),
                )

            # Translate each part (with truncation re-split)
            all_bodies: list[str] = []
            total_tokens_in = 0
            total_tokens_out = 0
            total_duration = 0
            total_cache_hit = 0
            total_cache_miss = 0
            model_name = ""
            is_first_part = True
            prompt_chapter_number = choose_display_number(
                chapter.chapter_number,
                chapter.title_original or "",
            )

            try:
                # Use a queue so truncated parts can be re-split and re-enqueued
                # Queue entries: (part_index_for_logs, part_text, has_overlap_prefix)
                part_queue = [
                    (i, text, i > 0 and self.chunk_overlap_paragraphs > 0)
                    for i, text in enumerate(parts)
                ]
                while part_queue:
                    part_idx, part_text, has_overlap_prefix = part_queue.pop(0)
                    part_label = f" (part {part_idx + 1}/{len(parts)})" if len(parts) > 1 else ""

                    prompt = build_translation_prompt(
                        source_text=part_text,
                        glossary_block=glossary_block,
                        chapter_number=prompt_chapter_number,
                        novel_metadata=self.novel_metadata,
                        previous_summary=previous_summary if is_first_part else "",
                        examples=self.examples,
                        stable_glossary_text=self._stable_glossary_text,
                        arc_summary=arc_summary if is_first_part else "",
                        arc_coverage=arc_coverage if is_first_part else "",
                        genre_profile=self.genre_profile,
                    )

                    # Pre-prompt token validation: force re-split if prompt exceeds context limit
                    if prompt.estimated_tokens > self.max_context_tokens:
                        reduced_limit = max(estimate_tokens(part_text) // 2, 500)
                        sub_parts = self._split_chapter(
                            part_text, reduced_limit,
                            overlap_paragraphs=self.chunk_overlap_paragraphs,
                        )
                        if len(sub_parts) > 1:
                            logger.warning(
                                "Worker %d: ch %d prompt %d tokens exceeds max %d, re-splitting part into %d",
                                self.worker_id, chapter.chapter_number,
                                prompt.estimated_tokens, self.max_context_tokens,
                                len(sub_parts),
                            )
                            new_entries = [
                                (
                                    part_idx,
                                    sp,
                                    has_overlap_prefix or (
                                        i > 0 and self.chunk_overlap_paragraphs > 0
                                    ),
                                )
                                for i, sp in enumerate(sub_parts)
                            ]
                            part_queue = new_entries + part_queue
                            parts = parts[:part_idx] + sub_parts + parts[part_idx + 1:]
                            continue

                    result = await self._translate_one(
                        prompt.messages, prompt.estimated_tokens, chapter.chapter_number,
                    )

                    if result is None:
                        chapter.status = ChapterStatus.ERROR
                        chapter.error_message = f"All retries exhausted{part_label}"
                        chapter.retry_count = self.retry_max
                        await session.commit()
                        return previous_summary

                    # Handle truncation: re-split this part into two halves (with overlap)
                    if result.truncated:
                        reduced_limit = max(estimate_tokens(part_text) // 2, 500)
                        sub_parts = self._split_chapter(
                            part_text, reduced_limit,
                            overlap_paragraphs=self.chunk_overlap_paragraphs,
                        )
                        if len(sub_parts) > 1:
                            logger.warning(
                                "Worker %d: ch %d%s truncated, re-splitting into %d sub-parts",
                                self.worker_id, chapter.chapter_number, part_label, len(sub_parts),
                            )
                            # Prepend sub-parts to the front of the queue
                            new_entries = [
                                (
                                    part_idx,
                                    sp,
                                    has_overlap_prefix or (
                                        i > 0 and self.chunk_overlap_paragraphs > 0
                                    ),
                                )
                                for i, sp in enumerate(sub_parts)
                            ]
                            part_queue = new_entries + part_queue
                            parts = parts[:part_idx] + sub_parts + parts[part_idx + 1:]
                            continue
                        # Single sub-part means it can't be split further — use truncated result
                        logger.warning(
                            "Worker %d: ch %d%s truncated but cannot split further, using partial",
                            self.worker_id, chapter.chapter_number, part_label,
                        )

                    # Strip overlap prefix from translated output to avoid duplication
                    body_part = self._strip_overlap(result.body) if has_overlap_prefix else result.body
                    all_bodies.append(body_part)
                    total_tokens_in += result.tokens_input
                    total_tokens_out += result.tokens_output
                    total_duration += result.duration_ms
                    total_cache_hit += result.cache_hit_tokens
                    total_cache_miss += result.cache_miss_tokens
                    model_name = result.model

                    if is_first_part:
                        chapter.title_translated = result.title
                        is_first_part = False

            except LLMError as e:
                logger.error("Worker %d: failed ch %d: %s", self.worker_id, chapter.chapter_number, e)
                chapter.status = ChapterStatus.ERROR
                chapter.error_message = str(e)
                await session.commit()
                await bus.emit(
                    PIPELINE_ERROR,
                    novel_id=novel_id,
                    chapter_num=chapter.chapter_number,
                    error=str(e),
                )
                return previous_summary

            # Compute cost
            chapter_cost = compute_cost(total_cache_hit, total_cache_miss, total_tokens_out, model=model_name)

            # Assemble raw translation
            raw_body = "\n\n".join(all_bodies)
            # Use pre-generated summary (already on the chapter object); never overwrite it
            raw_summary = (chapter.summary or "").strip()

            # ── Optional Refine Pass (TER) ──
            if self.refine_enabled:
                # Save raw translation to TranslationHistory
                next_version = 1
                history_entry = TranslationHistory(
                    chapter_id=chapter.id,
                    version=next_version,
                    translated_content=raw_body,
                    summary=raw_summary,
                    translator_model=model_name,
                    tokens_input=total_tokens_in,
                    tokens_output=total_tokens_out,
                )
                session.add(history_entry)
                await session.flush()

                # Build refine prompt
                refine_prompt = build_refine_prompt(
                    source_text=chapter.raw_content,
                    draft_translation=raw_body,
                    glossary_block=glossary_block,
                    chapter_number=prompt_chapter_number,
                    previous_summary=previous_summary,
                    examples=self.examples,
                    stable_glossary_text=self._stable_glossary_text,
                    genre_profile=self.genre_profile,
                )

                refine_result = await self._translate_one(
                    refine_prompt.messages,
                    refine_prompt.estimated_tokens,
                    chapter.chapter_number,
                    temperature=self.refine_temperature,
                    llm_override=self.refine_llm,
                )

                if refine_result is not None:
                    # Use refined body only (summary is pre-generated)
                    raw_body = refine_result.body
                    # Accumulate refine pass tokens/cost
                    total_tokens_in += refine_result.tokens_input
                    total_tokens_out += refine_result.tokens_output
                    total_duration += refine_result.duration_ms
                    total_cache_hit += refine_result.cache_hit_tokens
                    total_cache_miss += refine_result.cache_miss_tokens
                    chapter_cost += compute_cost(
                        refine_result.cache_hit_tokens,
                        refine_result.cache_miss_tokens,
                        refine_result.tokens_output,
                        model=refine_result.model or "",
                    )
                    logger.info(
                        "Worker %d: refined ch %d (%d→%d tokens, %dms)",
                        self.worker_id, chapter.chapter_number,
                        refine_result.tokens_input, refine_result.tokens_output,
                        refine_result.duration_ms,
                    )
                else:
                    logger.warning(
                        "Worker %d: refine failed for ch %d, keeping raw translation",
                        self.worker_id, chapter.chapter_number,
                    )

            # ── Deterministic CJK cleanup (no API pass in runtime translation) ──
            raw_body, body_replacements = self._glossary_replace_cjk(raw_body, glossary)
            raw_summary, summary_replacements = self._glossary_replace_cjk(raw_summary, glossary)
            replaced_total = body_replacements + summary_replacements
            if replaced_total > 0:
                logger.info(
                    "Worker %d: local glossary cleanup replaced %d residual CJK term(s) in ch %d "
                    "(body=%d, summary=%d)",
                    self.worker_id,
                    replaced_total,
                    chapter.chapter_number,
                    body_replacements,
                    summary_replacements,
                )

            if self._contains_cjk(raw_body) or self._contains_cjk(raw_summary):
                body_samples = ", ".join(self._cjk_samples(raw_body))
                summary_samples = ", ".join(self._cjk_samples(raw_summary))
                logger.warning(
                    "Worker %d: ch %d still has residual CJK after deterministic cleanup "
                    "(body: %s | summary: %s); keeping text as-is",
                    self.worker_id,
                    chapter.chapter_number,
                    body_samples or "n/a",
                    summary_samples or "n/a",
                )

            # Store final translation (preserve pre-generated summary)
            chapter.translated_content = raw_body
            chapter.summary = raw_summary
            chapter.status = ChapterStatus.TRANSLATED
            chapter.token_count_source = total_tokens_in
            chapter.token_count_target = total_tokens_out
            chapter.translation_model = model_name
            chapter.translation_duration_ms = total_duration
            chapter.cache_hit_tokens = total_cache_hit
            chapter.cache_miss_tokens = total_cache_miss
            chapter.translation_cost_usd = chapter_cost
            chapter.error_message = ""
            await session.commit()

            # Log with cache efficiency and cost
            parts_note = f" ({len(parts)} parts)" if len(parts) > 1 else ""
            cache_total = total_cache_hit + total_cache_miss
            cache_pct = (total_cache_hit / cache_total * 100) if cache_total > 0 else 0
            cache_note = f", cache {cache_pct:.0f}%" if cache_total > 0 else ""
            cost_note = f", ${chapter_cost:.4f}" if chapter_cost > 0 else ""
            logger.info(
                "Worker %d: translated ch %d%s (%d→%d tokens, %dms%s%s)",
                self.worker_id, chapter.chapter_number, parts_note,
                total_tokens_in, total_tokens_out, total_duration, cache_note, cost_note,
            )

            await bus.emit(
                CHAPTER_TRANSLATED,
                novel_id=novel_id,
                chapter_num=chapter.chapter_number,
                summary=chapter.summary or "",
            )

            return chapter.summary or ""

class ExtractionWorker:
    """Runs glossary extraction — single-pass or two-stage (scan → refine)."""

    CASCADE_TIMEOUT = 300.0  # seconds before trying next provider

    def __init__(
        self,
        llm: AbstractLLM,
        rate_limiter: DualRateLimiter,
        session_factory: async_sessionmaker[AsyncSession],
        token_budget: int = 40_000,
        stage1_temperature: float = 0.2,
        stage2_temperature: float = 0.6,
        extraction_temperature: float | None = None,  # backward-compat alias
        mode: str = "single",
        # Tiered cascade params (two_stage mode only)
        tiers: list[list[str]] | None = None,
        stage2_tiers: list[list[str]] | None = None,
        # Deprecated flat cascade params — auto-wrapped into single-tier
        cascade: list[str] | None = None,
        stage2_cascade: list[str] | None = None,
        circuit_breaker: ProviderCircuitBreaker | None = None,
        api_config: dict[str, APIProviderConfig] | None = None,
        llm_factory: Callable[[str], AbstractLLM] | None = None,
        rl_factory: Callable[[str], DualRateLimiter] | None = None,
        stage2_batch_size: int = 300,
        concurrency: int = 6,
        genre_profile: "GenreProfile | None" = None,
        chapters_per_batch: int = 1,  # smart extract: chapters per LLM call
    ):
        self.llm = llm  # single-pass LLM (or stage 1 default)
        self.rate_limiter = rate_limiter
        self.session_factory = session_factory
        self.token_budget = max(1, token_budget)
        if extraction_temperature is not None:
            # Legacy behavior: one shared temperature for both stages.
            self.stage1_temperature = extraction_temperature
            self.stage2_temperature = extraction_temperature
        else:
            self.stage1_temperature = stage1_temperature
            self.stage2_temperature = stage2_temperature
        self.mode = mode
        # Build tiered cascade: prefer explicit tiers, fall back to wrapping flat cascade
        self.tiers: list[list[str]] = tiers or ([cascade] if cascade else [])
        self.stage2_tiers: list[list[str]] = stage2_tiers or ([stage2_cascade] if stage2_cascade else [])
        self.circuit_breaker = circuit_breaker
        self.api_config = api_config or {}
        self._llm_factory = llm_factory
        self._rl_factory = rl_factory
        self.stage2_batch_size = stage2_batch_size
        self.concurrency = concurrency
        self.chapters_per_batch = max(1, chapters_per_batch)
        self.genre_profile = genre_profile
        # Per-extraction-run failure tracking: (chapter_id, chapter_number, reason)
        self.failed_chapters: list[tuple[int, int, str]] = []
        # Cache resolved LLMs/RLs per provider name
        self._llm_cache: dict[str, AbstractLLM] = {}
        self._rl_cache: dict[str, DualRateLimiter] = {}

    @staticmethod
    def _normalize_scan_term(term: dict) -> dict:
        """Normalize field names from various LLM response formats.

        Some models return 'name'/'note' instead of 'source'/'context'.
        """
        if "source" not in term and "name" in term:
            term["source"] = term.pop("name")
        if "context" not in term and "note" in term:
            term["context"] = term.pop("note")
        return term

    def _resolve_provider_from_tiers(self, tiers: list[list[str]]) -> str | None:
        """Resolve first available provider across tiers using circuit breaker."""
        available = set(self.api_config.keys())
        for tier in tiers:
            if not self.circuit_breaker:
                for name in tier:
                    if name in available:
                        return name
            else:
                result = self.circuit_breaker.resolve(tier, available)
                if result:
                    return result
        return None

    def _get_llm(self, provider_name: str) -> AbstractLLM:
        """Get or create LLM for a provider."""
        if provider_name not in self._llm_cache:
            if self._llm_factory:
                self._llm_cache[provider_name] = self._llm_factory(provider_name)
            else:
                raise ValueError(f"No LLM factory for provider: {provider_name}")
        return self._llm_cache[provider_name]

    def _get_rl(self, provider_name: str) -> DualRateLimiter:
        """Get or create rate limiter for a provider."""
        if provider_name not in self._rl_cache:
            if self._rl_factory:
                self._rl_cache[provider_name] = self._rl_factory(provider_name)
            else:
                return self.rate_limiter  # fallback
        return self._rl_cache[provider_name]

    async def _call_with_tiered_cascade(
        self,
        tiers: list[list[str]],
        messages: list[dict[str, str]],
        estimated_tokens: int,
        temperature: float,
        label: str = "",
        start_index: int = 0,
    ) -> ExtractionResult | None:
        """Call extract_terms with tiered cascade failover.

        Iterates tiers in order. Within each tier, filters to available
        (configured + not circuit-broken) providers, then round-robins
        using start_index. On timeout/error, trips the provider and tries
        the next in the same tier. Only moves to the next tier when the
        current tier is fully exhausted.
        Returns None if all tiers exhausted.
        """
        tried: list[str] = []
        available = set(self.api_config.keys())

        for tier in tiers:
            # Filter to available providers in this tier
            if self.circuit_breaker:
                tier_available = [
                    p for p in tier
                    if p in available and self.circuit_breaker.is_available(p)
                ]
            else:
                tier_available = [p for p in tier if p in available]

            if not tier_available:
                continue

            # Round-robin within tier using start_index
            n = len(tier_available)
            offset = start_index % n
            rotated = tier_available[offset:] + tier_available[:offset]

            for provider_name in rotated:
                tried.append(provider_name)
                llm = self._get_llm(provider_name)
                rl = self._get_rl(provider_name)

                try:
                    await rl.acquire(estimated_tokens)
                    result = await llm.extract_terms(messages, temperature=temperature)
                    # Track which provider/model produced this extraction result.
                    if not result.model:
                        result.model = str(getattr(llm, "model", "") or "")
                    result.provider = provider_name
                    return result

                except (RateLimitError, LLMError) as e:
                    logger.warning(
                        "Extraction%s failed on %s: %s, trying next provider",
                        f" ({label})" if label else "", provider_name, e,
                    )
                    if self.circuit_breaker:
                        self.circuit_breaker.trip(provider_name)

        logger.warning(
            "Extraction%s: all providers exhausted (tried: %s), skipping batch",
            f" ({label})" if label else "", ", ".join(tried),
        )
        return None

    @staticmethod
    def _group_chapters_by_token_budget(
        chapters_data: list[tuple[int, int, str]],
        token_budget: int,
    ) -> list[list[tuple[int, int, str]]]:
        """Group chapters into batches whose estimated tokens stay within budget."""
        if not chapters_data:
            return []

        batches: list[list[tuple[int, int, str]]] = []
        current_batch: list[tuple[int, int, str]] = []
        current_tokens = 0

        for chapter_data in chapters_data:
            chapter_tokens = estimate_tokens(chapter_data[2])

            # Flush current batch before adding this chapter if it would exceed budget.
            if current_batch and current_tokens + chapter_tokens > token_budget:
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0

            current_batch.append(chapter_data)
            current_tokens += chapter_tokens

        if current_batch:
            batches.append(current_batch)

        return batches

    async def extract_from_chapters(
        self, novel_id: int, chapter_ids: list[int]
    ) -> tuple[list[dict], set[int]]:
        """Run batched term extraction across chapters and merge results.

        In two_stage mode: stage 1 scans for {source, context} pairs using a
        cheap local model; stage 2 refines (translates, categorizes, filters)
        using a smarter model.  In single mode: behaves as before.

        Returns (terms, successful_chapter_ids).
        """
        self.failed_chapters = []
        if self.mode == "single_smart" and self.tiers:
            return await self._smart_extract(novel_id, chapter_ids)
        if self.mode == "two_stage" and self.tiers and self.stage2_tiers:
            return await self._two_stage_extract(novel_id, chapter_ids)
        return await self._single_extract(novel_id, chapter_ids)

    async def _load_chapters(
        self, chapter_ids: list[int]
    ) -> list[tuple[int, int, str]]:
        """Load chapter texts from DB, sorted by chapter number."""
        chapters_data: list[tuple[int, int, str]] = []
        async with self.session_factory() as session:
            for chapter_id in chapter_ids:
                chapter = await session.get(Chapter, chapter_id)
                if chapter and chapter.raw_content:
                    chapters_data.append((chapter.id, chapter.chapter_number, chapter.raw_content))
        chapters_data.sort(key=lambda item: item[1])
        return chapters_data

    async def _single_extract(
        self, novel_id: int, chapter_ids: list[int]
    ) -> tuple[list[dict], set[int]]:
        """Original single-pass extraction (full extraction prompt per batch)."""
        all_terms: dict[str, dict] = {}

        chapters_data = await self._load_chapters(chapter_ids)
        if not chapters_data:
            return [], set()

        batches = self._group_chapters_by_token_budget(chapters_data, self.token_budget)
        total_batches = len(batches)
        for batch_num, batch in enumerate(batches, start=1):
            ch_numbers = [ch[1] for ch in batch]
            ch_range = f"{ch_numbers[0]}-{ch_numbers[-1]}"
            batch_source_tokens = sum(estimate_tokens(ch[2]) for ch in batch)

            chapter_texts = [(ch_num, content) for _, ch_num, content in batch]

            prompt = build_extraction_prompt(
                chapter_texts=chapter_texts,
                chapter_range=ch_range,
                genre_profile=self.genre_profile,
            )

            logger.info(
                "Extraction batch %d/%d: chapters %s (%d ch, ~%d source tokens, ~%d prompt tokens)",
                batch_num,
                total_batches,
                ch_range,
                len(batch),
                batch_source_tokens,
                prompt.estimated_tokens,
            )

            await self.rate_limiter.acquire(prompt.estimated_tokens)

            max_retries = 3
            result = None
            for attempt in range(max_retries + 1):
                try:
                    result = await self.llm.extract_terms(prompt.messages, temperature=self.stage1_temperature)
                    break
                except RateLimitError as e:
                    wait = max(e.retry_after, 5.0 * (2 ** attempt))
                    logger.warning(
                        "Extraction batch %d/%d rate limited, waiting %.1fs (attempt %d/%d)",
                        batch_num, total_batches, wait, attempt + 1, max_retries,
                    )
                    await asyncio.sleep(wait)
                except LLMError as e:
                    if e.retryable and attempt < max_retries:
                        wait = 5.0 * (2 ** attempt)
                        logger.warning(
                            "Extraction batch %d/%d failed: %s, retrying in %.1fs (attempt %d/%d)",
                            batch_num, total_batches, e, wait, attempt + 1, max_retries,
                        )
                        await asyncio.sleep(wait)
                    else:
                        logger.error(
                            "Extraction batch %d/%d failed permanently: %s — skipping batch",
                            batch_num, total_batches, e,
                        )
                        break

            if result is None:
                logger.warning("Extraction batch %d/%d: no result, skipping", batch_num, total_batches)
                continue

            batch_new = 0
            model_name = str(getattr(self.llm, "model", "") or "")
            for term in result.terms:
                source = term.get("source", "").strip()
                if source and source not in all_terms:
                    enriched = dict(term)
                    enriched["_extraction_stage"] = "single"
                    if model_name:
                        enriched["_extraction_model"] = model_name
                    all_terms[source] = enriched
                    batch_new += 1

            logger.info(
                "Batch %d/%d: got %d terms (%d new unique), %d input / %d output tokens",
                batch_num, total_batches, len(result.terms), batch_new,
                result.tokens_input, result.tokens_output,
            )

        # Single-pass mode: all loaded chapters considered successful
        all_ids = {ch_id for ch_id, _, _ in chapters_data}
        return list(all_terms.values()), all_ids

    async def _stage1_scan(
        self, chapters_data: list[tuple[int, int, str]]
    ) -> tuple[list[dict], set[int]]:
        """Stage 1: scan each chapter individually, parallel with round-robin distribution.

        Returns (raw_terms, successful_chapter_ids). Failed chapters are recorded
        in self.failed_chapters.
        """
        all_raw: dict[str, dict] = {}
        successful_ids: set[int] = set()
        semaphore = asyncio.Semaphore(self.concurrency)
        total = len(chapters_data)

        logger.info("Stage-1 scan: %d chapters, concurrency %d", total, self.concurrency)

        async def scan_one(idx: int, chapter_data: tuple[int, int, str]) -> ExtractionResult | None:
            _ch_id, ch_num, content = chapter_data
            prompt = build_scan_ctx_prompt([(ch_num, content)], genre_profile=self.genre_profile)

            async with semaphore:
                logger.info(
                    "Stage-1 ch %d (%d/%d) started: ~%d prompt tokens",
                    ch_num, idx + 1, total, prompt.estimated_tokens,
                )
                result = await self._call_with_tiered_cascade(
                    self.tiers,
                    prompt.messages,
                    prompt.estimated_tokens,
                    self.stage1_temperature,
                    label=f"s1 ch{ch_num}",
                    start_index=idx,
                )

                if result is None:
                    logger.info("Stage-1 ch %d finished: no provider result", ch_num)
                else:
                    logger.info(
                        "Stage-1 ch %d finished via %s/%s: %d terms, %d in / %d out tokens",
                        ch_num,
                        result.provider or "unknown",
                        result.model or "unknown",
                        len(result.terms),
                        result.tokens_input,
                        result.tokens_output,
                    )
                return result

        tasks = [scan_one(i, ch) for i, ch in enumerate(chapters_data)]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, result in enumerate(results):
            ch_id, ch_num = chapters_data[i][0], chapters_data[i][1]
            if isinstance(result, BaseException):
                logger.warning("Stage-1 ch %d failed: %s", ch_num, result)
                self.failed_chapters.append((ch_id, ch_num, str(result)))
                continue
            if result is None:
                self.failed_chapters.append((ch_id, ch_num, "all providers exhausted"))
                continue
            if not result.terms:
                self.failed_chapters.append((ch_id, ch_num, "0 terms returned"))
                continue
            successful_ids.add(ch_id)
            for term in result.terms:
                term = self._normalize_scan_term(term)
                source = (term.get("source") or "").strip()
                if source and source not in all_raw:
                    term["chapter_number"] = ch_num
                    term["extraction_provider"] = result.provider or ""
                    term["extraction_model"] = result.model or ""
                    all_raw[source] = term

        logger.info(
            "Stage-1 complete: %d unique terms from %d chapters (%d failed)",
            len(all_raw), total, len(self.failed_chapters),
        )
        return list(all_raw.values()), successful_ids

    # Smart extract retry config
    SMART_MAX_RETRIES = 3
    SMART_RETRY_BACKOFF = [10.0, 30.0, 60.0]

    async def _smart_extract(
        self, novel_id: int, chapter_ids: list[int]
    ) -> tuple[list[dict], set[int]]:
        """Single-smart extraction: one model does extract+translate+categorize.

        Design for long-running extraction (hundreds of batches):
        - No semaphore: RPM rate limiter is the only gate. Requests take 5-15 min
          with thinking models, so fire at RPM pace and let them stream back.
        - Retry with backoff instead of circuit breaker trip (one provider = one
          transient error shouldn't kill the whole run).
        - Incremental persistence via on_batch_done callback so completed work
          survives crashes.
        """
        from src.modules.glossary.prompt_builder import build_smart_extract_prompt

        all_terms: list[dict] = []
        successful_ids: set[int] = set()

        chapters_data = await self._load_chapters(chapter_ids)
        if not chapters_data:
            return [], set()

        chapters_per_batch = getattr(self, "chapters_per_batch", 1)
        batches = [
            chapters_data[i : i + chapters_per_batch]
            for i in range(0, len(chapters_data), chapters_per_batch)
        ]
        total = len(batches)

        logger.info(
            "Smart extract: %d batches (%d chapters, %d per batch), RPM-gated",
            total, len(chapters_data), chapters_per_batch,
        )

        # Resolve the single provider (first available in first tier)
        provider_name = None
        available = set(self.api_config.keys()) if self.api_config else set()
        for tier in self.tiers:
            for p in tier:
                if p in available:
                    provider_name = p
                    break
            if provider_name:
                break
        if not provider_name:
            logger.error("Smart extract: no provider available in tiers %s", self.tiers)
            return [], set()

        llm = self._get_llm(provider_name)
        rl = self._get_rl(provider_name)

        async def extract_one(idx: int, batch: list[tuple[int, int, str]]) -> ExtractionResult | None:
            chapter_texts = [(ch_num, content) for _, ch_num, content in batch]
            ch_nums = [ch_num for _, ch_num, _ in batch]
            prompt = build_smart_extract_prompt(chapter_texts, genre_profile=self.genre_profile)

            for attempt in range(self.SMART_MAX_RETRIES + 1):
                try:
                    await rl.acquire(prompt.estimated_tokens)
                    logger.info(
                        "Smart extract batch %d/%d (ch %s) started: ~%d tok%s",
                        idx + 1, total, ch_nums, prompt.estimated_tokens,
                        f" (retry {attempt})" if attempt else "",
                    )
                    result = await llm.extract_terms(
                        prompt.messages, temperature=self.stage1_temperature,
                    )
                    if not result.model:
                        result.model = str(getattr(llm, "model", "") or "")
                    result.provider = provider_name

                    logger.info(
                        "Smart extract batch %d/%d via %s: %d terms, %d in / %d out tok",
                        idx + 1, total, provider_name,
                        len(result.terms), result.tokens_input, result.tokens_output,
                    )
                    return result

                except (RateLimitError, LLMError) as e:
                    if attempt < self.SMART_MAX_RETRIES:
                        wait = self.SMART_RETRY_BACKOFF[min(attempt, len(self.SMART_RETRY_BACKOFF) - 1)]
                        logger.warning(
                            "Smart extract batch %d/%d failed (attempt %d): %s — retrying in %.0fs",
                            idx + 1, total, attempt + 1, e, wait,
                        )
                        await asyncio.sleep(wait)
                    else:
                        logger.error(
                            "Smart extract batch %d/%d failed after %d retries: %s",
                            idx + 1, total, self.SMART_MAX_RETRIES, e,
                        )
                        return None

        # Fire all tasks — RPM limiter paces them, no semaphore needed
        tasks = [extract_one(i, batch) for i, batch in enumerate(batches)]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, result in enumerate(results):
            batch = batches[i]
            batch_ch_ids = {ch_id for ch_id, _, _ in batch}
            batch_ch_nums = [ch_num for _, ch_num, _ in batch]

            if isinstance(result, BaseException):
                logger.warning("Smart extract batch %d failed: %s", i + 1, result)
                for ch_id, ch_num, _ in batch:
                    self.failed_chapters.append((ch_id, ch_num, str(result)))
                continue
            if result is None:
                for ch_id, ch_num, _ in batch:
                    self.failed_chapters.append((ch_id, ch_num, "retries exhausted"))
                continue
            if not result.terms:
                for ch_id, ch_num, _ in batch:
                    self.failed_chapters.append((ch_id, ch_num, "0 terms returned"))
                continue

            successful_ids.update(batch_ch_ids)
            for term in result.terms:
                source = (term.get("source") or "").strip()
                if not source:
                    continue
                enriched = dict(term)
                enriched["_extraction_stage"] = "smart"
                enriched["extraction_provider"] = result.provider or ""
                enriched["extraction_model"] = result.model or ""
                enriched["chapter_number"] = batch_ch_nums[0]
                all_terms.append(enriched)

        logger.info(
            "Smart extract complete: %d terms (%d unique) from %d chapters (%d failed)",
            len(all_terms),
            len({(t.get("source") or "").strip() for t in all_terms}),
            len(chapters_data),
            len(self.failed_chapters),
        )
        return all_terms, successful_ids

    # Minimum fraction of input terms that stage 2 must return to be considered valid.
    # Below this threshold the response is treated as incomplete and retried.
    STAGE2_MIN_YIELD_RATIO = 0.30
    # Tier-0 (free) providers get this many retries before falling to paid tiers.
    TIER0_MAX_RETRIES = 4  # 5 total attempts: 1 original + 4 retries

    async def _stage2_refine(
        self,
        raw_terms: list[dict],
        on_batch_done: Callable[[list[dict]], Awaitable[None]] | None = None,
    ) -> list[dict]:
        """Stage 2: translate, categorize, grade confidence, and filter raw terms.

        Splits terms into batches sized by provider output token limits,
        then runs batches in parallel with round-robin distribution.
        Includes completeness validation: if a batch yields < 30% of input
        terms (or is truncated), it is retried with the next cascade provider.

        If *on_batch_done* is provided, it is called with each batch's refined
        terms immediately after success, enabling incremental persistence.
        """
        if not raw_terms:
            return []

        from itertools import groupby as _groupby

        batches: list[list[dict]] = []
        ceiling = self.stage2_batch_size
        current: list[dict] = []

        # Group by _batch_group (prefix-root, set by _sort_raw_terms)
        # so name+honorific variants (古清风 / 古清风长老) and compound
        # terms sharing a root stay in the same batch.
        for _, grp in _groupby(
            raw_terms,
            key=lambda t: t.get("_batch_group", t["source"]),
        ):
            group_items = list(grp)
            if len(group_items) > ceiling:
                # Group too large for one batch — flush current, split group at ceiling
                if current:
                    batches.append(current)
                    current = []
                for i in range(0, len(group_items), ceiling):
                    batches.append(group_items[i : i + ceiling])
            elif current and len(current) + len(group_items) > ceiling:
                # Group fits but would overflow current batch — flush, start fresh
                batches.append(current)
                current = group_items
            else:
                current.extend(group_items)

        if current:
            batches.append(current)

        # Largest batches first — they take longest and benefit most from
        # early dispatch in parallel, and are the most important groups.
        batches.sort(key=len, reverse=True)

        total_batches = len(batches)

        # Bound concurrent tasks in the rate-limiter queue to avoid thundering-herd
        # lock contention. rpm*3 keeps the pipeline full without thousands of coroutines
        # sleeping simultaneously in rl.acquire().
        s2_provider = (
            self.stage2_tiers[0][0]
            if self.stage2_tiers and self.stage2_tiers[0]
            else None
        )
        rpm_limit = self._get_rl(s2_provider).rpm if s2_provider else 60
        semaphore = asyncio.Semaphore(min(total_batches, rpm_limit * 3))
        refined: list[dict] = []
        refined_lock = asyncio.Lock()

        logger.info(
            "Stage-2 refine: %d terms in %d batches (rpm-paced)",
            len(raw_terms), total_batches,
        )

        async def refine_one(batch_num: int, batch: list[dict]) -> None:
            prompt = build_extraction_refine_prompt(batch, genre_profile=self.genre_profile)
            min_expected = max(1, int(len(batch) * self.STAGE2_MIN_YIELD_RATIO))

            async with semaphore:
                # Try cascade providers.
                # Tier 0 (free) gets TIER0_MAX_RETRIES retries on transient errors
                # before falling to paid tiers.  Paid tiers get one shot each.
                tried_providers: list[str] = []
                available = set(self.api_config.keys())

                for tier_idx, tier in enumerate(self.stage2_tiers):
                    if self.circuit_breaker:
                        tier_available = [
                            p for p in tier
                            if p in available and self.circuit_breaker.is_available(p)
                            and p not in tried_providers
                        ]
                    else:
                        tier_available = [
                            p for p in tier
                            if p in available and p not in tried_providers
                        ]

                    n = len(tier_available)
                    if not n:
                        continue
                    offset = batch_num % n
                    rotated = tier_available[offset:] + tier_available[:offset]

                    for provider_name in rotated:
                        tried_providers.append(provider_name)
                        llm = self._get_llm(provider_name)
                        rl = self._get_rl(provider_name)

                        # Free tier: retry up to TIER0_MAX_RETRIES times with backoff.
                        # Paid tiers: one attempt only.
                        max_attempts = 1 + self.TIER0_MAX_RETRIES if tier_idx == 0 else 1

                        for attempt in range(max_attempts):
                            if attempt > 0:
                                backoff = min(30, 5 * attempt)
                                logger.info(
                                    "Stage-2 batch %d/%d: retry %d/%d on %s in %ds",
                                    batch_num + 1, total_batches,
                                    attempt, self.TIER0_MAX_RETRIES,
                                    provider_name, backoff,
                                )
                                await asyncio.sleep(backoff)

                            try:
                                await rl.acquire(prompt.estimated_tokens)
                                logger.info(
                                    "Stage-2 batch %d/%d → %s: %d terms, ~%d prompt tokens",
                                    batch_num + 1, total_batches, provider_name,
                                    len(batch), prompt.estimated_tokens,
                                )
                                result = await llm.extract_terms(prompt.messages, temperature=self.stage2_temperature, json_mode=False)
                            except asyncio.TimeoutError:
                                logger.warning(
                                    "Stage-2 batch %d/%d timed out on %s (attempt %d/%d)",
                                    batch_num + 1, total_batches,
                                    provider_name, attempt + 1, max_attempts,
                                )
                                if attempt == max_attempts - 1 and self.circuit_breaker:
                                    self.circuit_breaker.trip(provider_name)
                                continue  # retry or exhaust → next provider
                            except RateLimitError as e:
                                wait = max(getattr(e, "retry_after", None) or 5, 5)
                                logger.warning(
                                    "Stage-2 batch %d/%d rate limited on %s "
                                    "(attempt %d/%d), retrying in %ds",
                                    batch_num + 1, total_batches,
                                    provider_name, attempt + 1, max_attempts, wait,
                                )
                                if attempt < max_attempts - 1:
                                    await asyncio.sleep(wait)
                                elif self.circuit_breaker:
                                    self.circuit_breaker.trip(provider_name)
                                continue  # retry or exhaust → next provider
                            except LLMError as e:
                                if getattr(e, "retryable", False) and attempt < max_attempts - 1:
                                    backoff = min(30, 5 * (attempt + 1))
                                    logger.warning(
                                        "Stage-2 batch %d/%d retryable error on %s "
                                        "(attempt %d/%d): %s, retrying in %ds",
                                        batch_num + 1, total_batches,
                                        provider_name, attempt + 1, max_attempts,
                                        e, backoff,
                                    )
                                    await asyncio.sleep(backoff)
                                    continue
                                logger.warning(
                                    "Stage-2 batch %d/%d hard error on %s: %s",
                                    batch_num + 1, total_batches, provider_name, e,
                                )
                                if self.circuit_breaker:
                                    self.circuit_breaker.trip(provider_name)
                                break  # non-retryable → next provider/tier

                            if not result.model:
                                result.model = str(getattr(llm, "model", "") or "")
                            result.provider = provider_name
                            model_name = str(result.model or "").strip()

                            # Completeness check: did the model return enough terms?
                            if result.truncated or len(result.terms) < min_expected:
                                logger.warning(
                                    "Stage-2 batch %d/%d via %s/%s: incomplete "
                                    "(%d terms, min %d, truncated=%s, attempt %d/%d)",
                                    batch_num + 1, total_batches,
                                    provider_name, model_name,
                                    len(result.terms), min_expected,
                                    result.truncated, attempt + 1, max_attempts,
                                )
                                if attempt < max_attempts - 1:
                                    continue  # retry same provider
                                if self.circuit_breaker:
                                    self.circuit_breaker.trip(provider_name)
                                break  # exhausted → next provider/tier

                            # Valid result — extract kept terms
                            kept = 0
                            batch_refined = []
                            for term in result.terms:
                                if term.get("keep", True):
                                    enriched = dict(term)
                                    enriched["_extraction_stage"] = "stage2"
                                    if provider_name:
                                        enriched["_extraction_provider"] = provider_name
                                    if model_name:
                                        enriched["_extraction_model"] = model_name
                                    batch_refined.append(enriched)
                                    kept += 1

                            async with refined_lock:
                                refined.extend(batch_refined)

                            if on_batch_done and batch_refined:
                                await on_batch_done(batch_refined)

                            logger.info(
                                "Stage-2 batch %d/%d via %s/%s: "
                                "%d processed, %d kept, %d in / %d out tokens",
                                batch_num + 1, total_batches,
                                provider_name, model_name,
                                len(result.terms), kept,
                                result.tokens_input, result.tokens_output,
                            )
                            return  # success — exit all loops

                # All providers exhausted for this batch
                logger.warning(
                    "Stage-2 batch %d/%d: all providers exhausted (tried: %s)",
                    batch_num + 1, total_batches, ", ".join(tried_providers),
                )

        tasks = [refine_one(i, batch) for i, batch in enumerate(batches)]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, result in enumerate(results):
            if isinstance(result, BaseException):
                logger.warning("Stage-2 batch %d failed: %s", i + 1, result)

        logger.info("Stage-2 complete: %d terms kept from %d input", len(refined), len(raw_terms))
        return refined

    async def stage1_only(
        self, chapter_ids: list[int],
    ) -> tuple[list[dict], set[int]]:
        """Run only stage-1 scan — returns raw {source, context} terms.

        Unlike extract_from_chapters, does NOT run stage-2 refinement.
        """
        self.failed_chapters = []
        chapters_data = await self._load_chapters(chapter_ids)
        if not chapters_data:
            return [], set()
        return await self._stage1_scan(chapters_data)

    async def stage2_only(
        self,
        raw_terms: list[dict],
        on_batch_done: Callable[[list[dict]], Awaitable[None]] | None = None,
    ) -> list[dict]:
        """Run only stage-2 refinement on pre-collected raw terms.

        Expects raw_terms as [{source, context, ...}, ...].
        """
        return await self._stage2_refine(raw_terms, on_batch_done=on_batch_done)

    async def _two_stage_extract(
        self, novel_id: int, chapter_ids: list[int]
    ) -> tuple[list[dict], set[int]]:
        """Full two-stage extraction: scan → refine."""
        chapters_data = await self._load_chapters(chapter_ids)
        if not chapters_data:
            return [], set()

        raw_terms, successful_ids = await self._stage1_scan(chapters_data)
        if not raw_terms:
            logger.info("Two-stage extraction: stage 1 returned no terms")
            return [], successful_ids

        logger.info(
            "Two-stage extraction: stage 1 found %d unique terms, sending to stage 2",
            len(raw_terms),
        )
        refined = await self._stage2_refine(raw_terms)
        return refined, successful_ids
