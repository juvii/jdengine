"""Producer-Consumer pipeline manager.

Orchestrates the translation of an entire novel:
- Chapters are translated sequentially within a novel (for context chaining)
- Multiple novels can run in parallel
- Graceful shutdown preserves state for resumption
"""

import asyncio
from collections import Counter
import json
import logging
import re

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.circuit_breaker import ProviderCircuitBreaker
from src.core.config import JDEngineConfig
from src.core.events import (
    ARC_SUMMARY_PROGRESS,
    EXTRACTION_PROGRESS,
    EXTRACTION_STAGE1_PROGRESS,
    EXTRACTION_STAGE2_PROGRESS,
    PIPELINE_COMPLETE,
    PIPELINE_PAUSED,
    PIPELINE_PROGRESS,
    SUMMARY_PROGRESS,
    bus,
)
from src.core.models import ArcSummary, Chapter, ChapterStatus, GlossaryCategory, GlossaryEntry, Novel, NovelStatus, RawExtractionTerm
from src.engine.rate_limit import DualRateLimiter
from src.engine.workers import (
    ExtractionWorker,
    TranslationWorker,
    compute_cost,
    extract_cjk_fragments,
)
from src.modules.glossary.genre_profiles import GenreProfile, resolve_profile
from src.modules.glossary.prompt_builder import CJKFragment, build_arc_summary_prompt, build_batch_cleanup_prompt, build_bridge_summary_prompt, build_chapter_summary_prompt, build_cleanup_prompt, build_summary_cjk_repair_prompt
from src.modules.glossary.scanner import GlossaryScanner, estimate_tokens
from src.modules.llm.base import AbstractLLM
from src.modules.llm.openai_compat import OpenAICompatibleLLM

logger = logging.getLogger(__name__)

def _sort_raw_terms(terms: list[dict]) -> list[dict]:
    """Sort terms for batch cohesion using prefix-root detection + suffix.

    1. Build a set of all source terms.
    2. For each term, find the shortest other term (len >= 2) that is a
       prefix of it — this is its "root".  E.g. 古清风长老 → root 古清风.
    3. Sort by (root, suffix, term):
       - Rooted terms group with their parent and siblings, so the model
         can deduplicate name+honorific variants (古清风 vs 古清风长老).
       - Within a root group, suffix sub-sorts for structural cohesion.
       - Self-rooted terms (no shorter prefix match) naturally cluster
         by their own value.
    """
    term_set = {t["source"] for t in terms}

    # Map each term to its shortest prefix-root (if one exists).
    roots: dict[str, str] = {}
    for t in terms:
        src = t["source"]
        for end in range(2, len(src)):
            prefix = src[:end]
            if prefix in term_set:
                roots[src] = prefix
                break  # shortest wins

    def _key(t: dict) -> tuple[str, str, str]:
        term = t["source"]
        root = roots.get(term, term)  # self if no shorter prefix
        suffix = term[-2:] if len(term) >= 2 else term
        return (root, suffix, term)

    sorted_terms = sorted(terms, key=_key)

    # Tag each term with its batch-group key so the downstream batcher
    # can groupby without re-deriving roots.
    for t in sorted_terms:
        t["_batch_group"] = roots.get(t["source"], t["source"])

    return sorted_terms


class TranslationPipeline:
    """Manages the end-to-end translation of novels."""
    _ARC_PREV_SUMMARY_MAX_TOKENS = 1200
    _ARC_RESULT_MAX_TOKENS = 1000
    _ARC_GENERATION_MAX_OUTPUT_TOKENS = 131072
    _ARC_PROMPT_MAX_TOKENS = 12_000
    _ARC_CHAPTER_SUMMARIES_MAX_TOKENS = 8_000

    def __init__(self, config: JDEngineConfig, session_factory: async_sessionmaker[AsyncSession]):
        self.config = config
        self.session_factory = session_factory
        self._shutdown = asyncio.Event()
        self._active_tasks: dict[int, asyncio.Task] = {}  # novel_id → task
        self.circuit_breaker = ProviderCircuitBreaker(
            cooldown_seconds=self.config.pipeline.circuit_breaker_cooldown,
        )

    def _resolve_provider(self, role_provider: str) -> str:
        """Resolve a provider name: empty string falls back to routing.fallback, then default."""
        routing = self.config.translation.routing
        if role_provider and role_provider in self.config.api:
            return role_provider
        if routing.fallback and routing.fallback in self.config.api:
            return routing.fallback
        return routing.default

    def _create_llm(self, provider_name: str | None = None) -> AbstractLLM:
        """Create an LLM client from config."""
        name = provider_name or self.config.translation.routing.default
        provider = self.config.api.get(name)
        if not provider:
            raise ValueError(f"Unknown LLM provider: {name}")

        return OpenAICompatibleLLM(
            base_url=provider.base_url,
            api_key=provider.api_key,
            model=provider.model,
            temperature=provider.temperature if provider.temperature is not None else self.config.translation.temperature,
            top_p=provider.top_p,
            presence_penalty=provider.presence_penalty,
            max_tokens=provider.max_output_tokens,
            frequency_penalty=self.config.translation.frequency_penalty,
            no_frequency_penalty=provider.no_frequency_penalty,
            timeout=provider.timeout,
            no_json_mode=provider.no_json_mode,
            extra_body=provider.extra_body,
        )

    def _resolve_cascade_provider(self, cascade: list[str]) -> str | None:
        """Resolve first available (configured + not circuit-broken) provider from cascade."""
        available = set(self.config.api.keys())
        return self.circuit_breaker.resolve(cascade, available)

    def _create_rate_limiter(self, provider_name: str | None = None) -> DualRateLimiter:
        """Create a rate limiter from config."""
        name = provider_name or self.config.translation.routing.default
        provider = self.config.api.get(name)
        if not provider:
            raise ValueError(f"Unknown LLM provider: {name}")
        return DualRateLimiter(rpm=provider.max_rpm, tpm=provider.max_tpm)

    def _create_llm_for_role(self, role: str) -> tuple[AbstractLLM, DualRateLimiter, str]:
        """Create an LLM client and rate limiter for a specific role.

        Roles: 'translation', 'extraction', 'cleanup', 'refine'.
        Returns (llm, rate_limiter, resolved_provider_name).
        """
        routing = self.config.translation.routing
        role_map = {
            "extraction": routing.extraction_provider,
            "cleanup": routing.cleanup_provider,
            "refine": routing.refine_provider,
            "context": routing.context_provider,
        }
        if role in role_map:
            provider_name = self._resolve_provider(role_map[role])
        else:
            provider_name = routing.default

        llm = self._create_llm(provider_name)
        rate_limiter = self._create_rate_limiter(provider_name)
        return llm, rate_limiter, provider_name

    def _create_worker(
        self,
        worker_id: int,
        llm: AbstractLLM,
        rate_limiter: DualRateLimiter,
        scanner: GlossaryScanner,
        examples: list[tuple[str, str] | tuple[str, str, str]],
        refine_llm: AbstractLLM | None = None,
        translation_tiers_override: list[list[str]] | None = None,
        novel_metadata: str = "",
        genre_profile: "GenreProfile | None" = None,
    ) -> TranslationWorker:
        """Create a TranslationWorker instance."""
        translation_tiers = (
            translation_tiers_override
            if translation_tiers_override is not None
            else self.config.translation.routing.translation_tiers
        )
        return TranslationWorker(
            worker_id=worker_id,
            llm=llm,
            rate_limiter=rate_limiter,
            session_factory=self.session_factory,
            glossary_scanner=scanner,
            glossary_token_budget=self.config.translation.glossary_token_budget,
            max_source_tokens=self.config.translation.max_source_tokens,
            retry_max=self.config.pipeline.retry_max,
            retry_delay=self.config.pipeline.retry_delay_seconds,
            examples=examples,
            refine_enabled=self.config.translation.refine_enabled,
            refine_temperature=self.config.translation.refine_temperature,
            cleanup_timeout=self.config.translation.cleanup_timeout_seconds,
            chunk_overlap_paragraphs=self.config.translation.chunk_overlap_paragraphs,
            max_context_tokens=self.config.translation.max_context_tokens,
            refine_llm=refine_llm,
            novel_metadata=novel_metadata,
            genre_profile=genre_profile,
            # Tiered cascade params
            translation_tiers=translation_tiers or None,
            circuit_breaker=None,  # translation workers handle fallback via per-worker tiers, no shared circuit state needed
            api_config=self.config.api if translation_tiers else None,
            llm_factory=self._create_llm if translation_tiers else None,
            rl_factory=self._create_rate_limiter if translation_tiers else None,
        )

    @staticmethod
    def _build_parallel_worker_tiers(
        translation_tiers: list[list[str]],
        concurrency: int,
    ) -> list[list[list[str]]]:
        """Build per-worker tier overrides for parallel translation.

        If the top tier has exactly two providers, split workers roughly 50/50
        and pin each worker to one provider to cap parallel load per provider.
        """
        if concurrency <= 0:
            return []
        if not translation_tiers:
            return [[] for _ in range(concurrency)]

        first_tier = translation_tiers[0]
        if len(first_tier) != 2:
            return [[list(tier) for tier in translation_tiers] for _ in range(concurrency)]

        primary_a, primary_b = first_tier
        a_count = (concurrency + 1) // 2
        b_count = concurrency - a_count

        # Keep the remaining tiers (beyond the first) to pass through as tail fallback.
        tail_tiers = [list(tier) for tier in translation_tiers[1:]]

        overrides: list[list[list[str]]] = []
        # Each worker gets its pinned primary first, then the other provider as fallback,
        # then any remaining tiers. This preserves the 50/50 load split in the happy path
        # but allows cross-over when the primary provider is slow/down.
        overrides.extend([[primary_a], [primary_b]] + tail_tiers for _ in range(a_count))
        overrides.extend([[primary_b], [primary_a]] + tail_tiers for _ in range(b_count))
        return overrides

    async def _recover_stuck_chapters(self, novel_id: int) -> int:
        """Reset chapters stuck in TRANSLATING (from a crash) back to SCRAPED."""
        async with self.session_factory() as session:
            result = await session.execute(
                select(Chapter)
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.status == ChapterStatus.TRANSLATING,
                )
            )
            stuck = list(result.scalars().all())
            for ch in stuck:
                ch.status = ChapterStatus.SCRAPED
                ch.error_message = "recovered from stuck TRANSLATING state"
            if stuck:
                await session.commit()
                logger.info("Recovered %d stuck chapters for novel %d", len(stuck), novel_id)
            return len(stuck)

    async def translate_novel(self, novel_id: int, chapter_limit: int = 0):
        """Translate pending chapters of a novel.

        Args:
            novel_id: Novel to translate.
            chapter_limit: Max chapters to translate this run (0 = unlimited).

        Supports resume: skips already-translated chapters, recovers
        stuck TRANSLATING chapters, and picks up context from the
        last translated chapter's summary.
        """
        llm = self._create_llm()
        rate_limiter = self._create_rate_limiter()
        scanner = GlossaryScanner(
            max_recursion=self.config.glossary.max_recursion_depth,
            sticky_chapters=self.config.glossary.sticky_chapters,
        )
        examples = [
            (ex.source, ex.target, ex.annotation) if ex.annotation else (ex.source, ex.target)
            for ex in self.config.translation.examples
        ]

        # Provider-specific LLM instances for refine role.
        refine_llm, _, refine_provider = self._create_llm_for_role("refine")

        # Log translation routing
        translation_tiers = self.config.translation.routing.translation_tiers
        if translation_tiers:
            logger.info(
                "Translation cascade enabled: tiers=%s",
                translation_tiers,
            )
        else:
            logger.info("Translation using default provider: %s", self.config.translation.routing.default)

        if refine_provider != self.config.translation.routing.default:
            logger.info("Refine routed to provider: %s", refine_provider)

        # Build novel metadata string and resolve genre profile
        novel_metadata = ""
        genre_profile: GenreProfile | None = None
        async with self.session_factory() as session:
            novel = await session.get(Novel, novel_id)
            if novel:
                parts = []
                if novel.genre_translated:
                    parts.append(f"Genre: {novel.genre_translated}")
                if novel.author_romanized or novel.author:
                    parts.append(f"Author: {novel.author_romanized or novel.author}")
                if novel.synopsis_translated:
                    parts.append(f"Synopsis: {novel.synopsis_translated[:300]}")
                novel_metadata = "\n".join(parts)
                genre_profile = resolve_profile(
                    genre_profile_override=novel.genre_profile,
                    genre_translated=novel.genre_translated,
                )
                logger.info("Genre profile: %s (%s)", genre_profile.name, genre_profile.display_name)

        # Sequential worker (always needed)
        worker = self._create_worker(
            0, llm, rate_limiter, scanner, examples,
            refine_llm=refine_llm,
            novel_metadata=novel_metadata,
            genre_profile=genre_profile,
        )

        # Recover from previous crash
        await self._recover_stuck_chapters(novel_id)

        async with self.session_factory() as session:
            novel = await session.get(Novel, novel_id)
            if not novel:
                logger.error("Novel %d not found", novel_id)
                return
            novel.status = NovelStatus.TRANSLATING
            await session.commit()

            # Count already-translated for progress display
            done_result = await session.execute(
                select(func.count())
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.status == ChapterStatus.TRANSLATED,
                )
            )
            already_done = done_result.scalar() or 0

            # Get chapters to translate (ordered by chapter number)
            query = (
                select(Chapter)
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.status.in_([ChapterStatus.SCRAPED, ChapterStatus.ERROR]),
                    Chapter.raw_content != "",
                )
                .order_by(Chapter.chapter_number)
            )
            if chapter_limit > 0:
                query = query.limit(chapter_limit)
            result = await session.execute(query)
            chapters = list(result.scalars().all())

        if not chapters:
            logger.info("No chapters to translate for novel %d", novel_id)
            return

        # Translation no longer auto-extracts glossary terms.
        # Warn early so operators run manual glossary extraction first.
        async with self.session_factory() as session:
            glossary_count = await session.scalar(
                select(func.count()).select_from(GlossaryEntry).where(GlossaryEntry.novel_id == novel_id)
            )
        if not glossary_count:
            logger.warning(
                "Novel %d has no glossary entries. "
                "Translate will continue, but run `python main.py extract %d` beforehand for better term consistency.",
                novel_id,
                novel_id,
            )

        total = already_done + len(chapters)
        limit_note = f" (limited to {chapter_limit})" if chapter_limit > 0 else ""
        if already_done > 0:
            logger.info(
                "Resuming novel %d: %d already done, %d queued%s (of %d total)",
                novel_id, already_done, len(chapters), limit_note, total,
            )
        else:
            logger.info("Starting translation of %d chapters for novel %d%s", len(chapters), novel_id, limit_note)

        # ── Pre-summarize ──
        if self.config.translation.pre_summarize:
            await self._pre_summarize_chapters(novel_id)
            if self._shutdown.is_set():
                async with self.session_factory() as session:
                    novel = await session.get(Novel, novel_id)
                    if novel:
                        novel.status = NovelStatus.PAUSED
                        await session.commit()
                await bus.emit(PIPELINE_PAUSED, novel_id=novel_id)
                logger.info("Pipeline paused during pre-summarization for novel %d", novel_id)
                return

            await self._pre_generate_arc_summaries(novel_id)
            if self._shutdown.is_set():
                async with self.session_factory() as session:
                    novel = await session.get(Novel, novel_id)
                    if novel:
                        novel.status = NovelStatus.PAUSED
                        await session.commit()
                await bus.emit(PIPELINE_PAUSED, novel_id=novel_id)
                logger.info("Pipeline paused during arc pre-generation for novel %d", novel_id)
                return

        # ── Phase 1: Sequential warm-up (single ordered stream) ──
        seq_count = max(0, self.config.translation.sequential_chapters)
        seq_slice = chapters[:seq_count]
        parallel_remaining = chapters[seq_count:]

        completed = already_done
        shutdown_clean = False

        # Seed context from the latest chapter summary before the first queued chapter.
        previous_summary = await self._get_last_summary_before_chapter(
            novel_id,
            chapters[0].chapter_number,
        )
        if previous_summary and already_done > 0:
            logger.info(
                "Resumed context chain from chapter %d",
                max(0, chapters[0].chapter_number - 1),
            )

        prev_chapter_num: int | None = None
        for chapter in seq_slice:
            if self._shutdown.is_set():
                logger.info("Pipeline shutdown requested, stopping at chapter %d", chapter.chapter_number)
                shutdown_clean = True
                break

            chapter_previous_summary = previous_summary
            if prev_chapter_num is None or chapter.chapter_number != prev_chapter_num + 1:
                chapter_previous_summary = await self._get_last_summary_before_chapter(
                    novel_id,
                    chapter.chapter_number,
                )

            chapter_arc_summary, chapter_arc_boundary = await self._get_arc_summary_for_chapter_with_boundary(
                novel_id,
                chapter.chapter_number,
            )
            previous_summary = await worker.process_chapter(
                chapter_id=chapter.id,
                novel_id=novel_id,
                previous_summary=chapter_previous_summary,
                arc_summary=chapter_arc_summary,
                arc_coverage=self._format_arc_coverage_for_prompt(
                    chapter_arc_boundary,
                    chapter.chapter_number,
                ),
            )
            prev_chapter_num = chapter.chapter_number

            completed += 1
            await bus.emit(
                PIPELINE_PROGRESS,
                novel_id=novel_id,
                completed=completed,
                total=total,
                pct=completed / total,
            )

        # ── Phase 3: Parallel remainder ──
        if parallel_remaining and not shutdown_clean:
            fallback_summary = previous_summary
            summary_window = max(0, self.config.translation.parallel_summary_window)
            concurrency = self.config.translation.concurrency
            base_tiers = self.config.translation.routing.translation_tiers or []

            # Resolve RPM from first-tier provider
            first_tier = (base_tiers or [[]])[0]
            first_provider = first_tier[0] if first_tier else None
            if first_provider and first_provider in self.config.api:
                rpm_limit = self.config.api[first_provider].max_rpm or 60
            else:
                rpm_limit = 60

            use_rpm_mode = concurrency == 0

            if use_rpm_mode:
                rpm_done = await self._translate_parallel_rpm(
                    novel_id=novel_id,
                    chapters=parallel_remaining,
                    provider_name=first_provider,
                    rpm_limit=rpm_limit,
                    scanner=scanner,
                    glossary_budget=self.config.translation.glossary_token_budget,
                    max_source_tokens=self.config.translation.max_source_tokens,
                    novel_metadata=novel_metadata,
                    examples=examples,
                    genre_profile=genre_profile,
                    summary_window=summary_window,
                    fallback_summary=fallback_summary,
                    total_for_progress=total,
                    completed_offset=completed,
                )
                completed += rpm_done

            else:
                # ── Worker-pool mode (concurrency > 0) ──
                # Fixed pool of N workers, each with own RL, chunked dispatch.
                chunk_size = max(1, concurrency)

                logger.info(
                    "Starting parallel phase (worker mode): %d chapters with %d workers (chunk size %d)",
                    len(parallel_remaining), concurrency, chunk_size,
                )

                worker_tier_overrides = self._build_parallel_worker_tiers(base_tiers, concurrency)
                first_choice_counts = Counter(
                    tiers[0][0]
                    for tiers in worker_tier_overrides
                    if tiers and tiers[0]
                )
                if len(first_choice_counts) > 1:
                    split_note = ", ".join(
                        f"{provider}={count}"
                        for provider, count in sorted(first_choice_counts.items())
                    )
                    logger.info("Parallel provider split (worker-pinned): %s", split_note)

                workers = [
                    self._create_worker(
                        i + 1,
                        llm,
                        rate_limiter,
                        scanner,
                        examples,
                        refine_llm=refine_llm,
                        translation_tiers_override=worker_tier_overrides[i],
                        novel_metadata=novel_metadata,
                        genre_profile=genre_profile,
                    )
                    for i in range(concurrency)
                ]

                semaphore = asyncio.Semaphore(concurrency)
                progress_lock = asyncio.Lock()

                async def _translate_one_worker(
                    pool_worker: TranslationWorker,
                    chapter: Chapter,
                    context_summary: str,
                    arc_context: str,
                    arc_coverage: str,
                ):
                    nonlocal completed, shutdown_clean
                    async with semaphore:
                        if self._shutdown.is_set():
                            return

                        try:
                            await pool_worker.process_chapter(
                                chapter_id=chapter.id,
                                novel_id=novel_id,
                                previous_summary=context_summary,
                                arc_summary=arc_context,
                                arc_coverage=arc_coverage,
                            )
                        except Exception:
                            logger.exception(
                                "Worker %d failed on chapter %d",
                                pool_worker.worker_id, chapter.chapter_number,
                            )
                            return

                        async with progress_lock:
                            completed += 1
                            await bus.emit(
                                PIPELINE_PROGRESS,
                                novel_id=novel_id,
                                completed=completed,
                                total=total,
                                pct=completed / total,
                            )

                for chunk_start in range(0, len(parallel_remaining), chunk_size):
                    if self._shutdown.is_set():
                        shutdown_clean = True
                        break

                    chunk = parallel_remaining[chunk_start:chunk_start + chunk_size]

                    context_by_chapter = await self._build_parallel_context_for_chunk(
                        novel_id=novel_id,
                        chunk=chunk,
                        summary_window=summary_window,
                        fallback_summary=fallback_summary,
                    )
                    arc_by_chapter = await self._build_parallel_arc_context_meta_for_chunk(
                        novel_id=novel_id,
                        chunk=chunk,
                    )
                    tasks = []
                    for i, ch in enumerate(chunk):
                        arc_summary, arc_boundary = arc_by_chapter.get(ch.id, ("", 0))
                        tasks.append(
                            asyncio.create_task(
                                _translate_one_worker(
                                    workers[(chunk_start + i) % concurrency],
                                    ch,
                                    context_by_chapter.get(ch.id, fallback_summary),
                                    arc_summary,
                                    self._format_arc_coverage_for_prompt(
                                        arc_boundary,
                                        ch.chapter_number,
                                    ),
                                )
                            )
                        )
                    await asyncio.gather(*tasks, return_exceptions=True)

            if self._shutdown.is_set():
                shutdown_clean = True

        # ── Update novel status ──
        final_status: NovelStatus | None = None
        async with self.session_factory() as session:
            novel = await session.get(Novel, novel_id)
            if not novel:
                return

            if shutdown_clean:
                novel.status = NovelStatus.PAUSED
                final_status = NovelStatus.PAUSED
                await session.commit()
                logger.info("Novel %d paused — resume with: python main.py translate %d", novel_id, novel_id)
            else:
                remaining = await session.execute(
                    select(func.count())
                    .where(
                        Chapter.novel_id == novel_id,
                        Chapter.status.in_([ChapterStatus.SCRAPED, ChapterStatus.PENDING, ChapterStatus.ERROR]),
                    )
                )
                if (remaining.scalar() or 0) == 0:
                    novel.status = NovelStatus.COMPLETE
                    final_status = NovelStatus.COMPLETE
                    await session.commit()
                else:
                    novel.status = NovelStatus.PAUSED
                    final_status = NovelStatus.PAUSED
                    await session.commit()

        if final_status == NovelStatus.COMPLETE:
            await bus.emit(PIPELINE_COMPLETE, novel_id=novel_id)
            logger.info("Translation complete for novel %d", novel_id)
        else:
            await bus.emit(PIPELINE_PAUSED, novel_id=novel_id)
            logger.info("Translation paused for novel %d", novel_id)

    @staticmethod
    def _parse_batch_cleanup_response(raw_response: str) -> dict[int, str]:
        """Parse batch cleanup JSON into fragment-id -> English replacement."""
        if not raw_response or not raw_response.strip():
            return {}

        text = raw_response.strip()
        fence_match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()

        parsed: object | None = None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            bracket_match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
            if bracket_match:
                try:
                    parsed = json.loads(bracket_match.group(1))
                except json.JSONDecodeError:
                    return {}
            else:
                return {}

        if isinstance(parsed, list):
            rows = parsed
        elif isinstance(parsed, dict):
            if isinstance(parsed.get("replacements"), list):
                rows = parsed["replacements"]
            elif isinstance(parsed.get("data"), list):
                rows = parsed["data"]
            else:
                rows = [parsed]
        else:
            return {}

        replacements: dict[int, str] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            raw_id = row.get("id")
            raw_english = (
                row.get("english")
                or row.get("translation")
                or row.get("target")
                or row.get("text")
            )
            if raw_id is None or not isinstance(raw_english, str):
                continue
            try:
                frag_id = int(raw_id)
            except (TypeError, ValueError):
                continue
            english = raw_english.strip()
            if not english or TranslationWorker._contains_cjk(english):
                continue
            replacements[frag_id] = english

        return replacements

    @staticmethod
    def _apply_replacements(text: str, replacements: list[tuple[str, str]]) -> str:
        """Single-pass regex replacement of multiple fragments (longest-first)."""
        if not text or not replacements:
            return text

        lookup = {frag: eng for frag, eng in replacements}
        sorted_frags = sorted(lookup, key=len, reverse=True)
        pattern = re.compile("|".join(re.escape(f) for f in sorted_frags))
        return pattern.sub(lambda m: lookup[m.group(0)], text)

    @staticmethod
    def _ensure_boundary_spacing(
        text: str, start: int, end: int, replacement: str,
    ) -> str:
        """Add spaces at splice boundaries to prevent merged words.

        Checks the character before *start* and after *end* in *text*
        against the edges of *replacement* and inserts a space when two
        alphanumeric characters would otherwise collide.
        """
        if not replacement:
            return replacement

        # Left boundary: character just before the splice zone
        if start > 0:
            left_char = text[start - 1]
            first_repl = replacement[0]
            if left_char.isalnum() and first_repl.isalnum():
                replacement = " " + replacement
            elif left_char in ".!?,;:'\"\u201c\u201d" and first_repl.isalpha():
                # Punctuation followed directly by letter — add space
                replacement = " " + replacement

        # Right boundary: character just after the splice zone
        if end < len(text):
            right_char = text[end]
            last_repl = replacement[-1] if replacement else ""
            if last_repl.isalnum() and right_char.isalnum():
                replacement = replacement + " "
            elif last_repl.isalnum() and right_char in ".,;:":
                pass  # no space before trailing punctuation
            elif last_repl in ".!?,;:'\"\u201d" and right_char.isalpha():
                replacement = replacement + " "

        return replacement

    @staticmethod
    def _replace_fragment_at_position(
        text: str,
        fragment: str,
        position: int,
        replacement: str,
    ) -> str:
        """Replace one fragment at its recorded position; fallback to first occurrence."""
        if not text or not fragment:
            return text

        start = position
        end = start + len(fragment)
        if not (0 <= start <= len(text) and text[start:end] == fragment):
            # fallback to first occurrence
            start = text.find(fragment)
            if start < 0:
                return text
            end = start + len(fragment)

        replacement = TranslationPipeline._ensure_boundary_spacing(
            text, start, end, replacement,
        )
        return text[:start] + replacement + text[end:]

    async def _fallback_per_chapter_cleanup(
        self,
        chapters: list[Chapter],
        llm: AbstractLLM,
        rate_limiter: DualRateLimiter,
    ) -> int:
        """DEPRECATED: fallback per-chapter API cleanup (inactive in translate_novel).

        Retained temporarily for compatibility with legacy/manual tooling.
        """
        cleaned = 0
        for chapter in chapters:
            body_text = chapter.translated_content or ""
            if not TranslationWorker._contains_cjk(body_text):
                continue

            prompt = build_cleanup_prompt(
                source_text=chapter.raw_content or "",
                draft_body=body_text,
                chapter_number=chapter.chapter_number,
            )

            try:
                await rate_limiter.acquire(prompt.estimated_tokens)
                cleanup_timeout = self.config.translation.cleanup_timeout_seconds
                result = await asyncio.wait_for(
                    llm.translate(
                        prompt.messages,
                        temperature=self.config.translation.refine_temperature,
                    ),
                    timeout=cleanup_timeout,
                )
                if result.rate_limit_headers:
                    rate_limiter.update_from_headers(result.rate_limit_headers)
                actual_tokens = result.tokens_input + result.tokens_output
                rate_limiter.report_actual_usage(actual_tokens, prompt.estimated_tokens)
            except asyncio.TimeoutError:
                logger.warning(
                    "Fallback cleanup timed out for chapter %d after %.0fs",
                    chapter.chapter_number,
                    self.config.translation.cleanup_timeout_seconds,
                )
                continue
            except Exception:
                logger.exception(
                    "Fallback cleanup failed for chapter %d",
                    chapter.chapter_number,
                )
                continue

            before_count = TranslationWorker._count_cjk_chars(body_text)
            after_count = TranslationWorker._count_cjk_chars(result.body)

            chapter.translation_cost_usd = (chapter.translation_cost_usd or 0.0) + compute_cost(
                result.cache_hit_tokens,
                result.cache_miss_tokens,
                result.tokens_output,
                model=result.model or "",
            )
            chapter.token_count_source = (chapter.token_count_source or 0) + result.tokens_input
            chapter.token_count_target = (chapter.token_count_target or 0) + result.tokens_output
            chapter.translation_duration_ms = (chapter.translation_duration_ms or 0) + result.duration_ms
            chapter.cache_hit_tokens = (chapter.cache_hit_tokens or 0) + result.cache_hit_tokens
            chapter.cache_miss_tokens = (chapter.cache_miss_tokens or 0) + result.cache_miss_tokens

            if after_count <= before_count:
                chapter.translated_content = result.body
            if after_count == 0 and before_count > 0:
                cleaned += 1

        return cleaned

    async def _batch_cleanup_chapters(
        self,
        novel_id: int,
        chapter_ids: list[int],
        llm: AbstractLLM,
        rate_limiter: DualRateLimiter,
    ) -> int:
        """DEPRECATED: batch API cleanup for residual CJK (inactive in translate_novel).

        Retained temporarily for compatibility with legacy/manual tooling.
        """
        if not chapter_ids:
            return 0

        async with self.session_factory() as session:
            result = await session.execute(
                select(Chapter)
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.id.in_(chapter_ids),
                )
                .order_by(Chapter.chapter_number.asc())
            )
            chapters = list(result.scalars().all())
            if not chapters:
                return 0

            # Stage 0: glossary-backed code replacement before extracting fragments
            glossary_result = await session.execute(
                select(GlossaryEntry).where(GlossaryEntry.novel_id == novel_id)
            )
            glossary_entries = list(glossary_result.scalars().all())

            total_code_replacements = 0
            for chapter in chapters:
                body = chapter.translated_content or ""
                summary = chapter.summary or ""
                new_body, body_count = TranslationWorker._glossary_replace_cjk(body, glossary_entries)
                new_summary, summary_count = TranslationWorker._glossary_replace_cjk(summary, glossary_entries)
                replacements = body_count + summary_count
                if replacements > 0:
                    chapter.translated_content = new_body
                    chapter.summary = new_summary
                    total_code_replacements += replacements

            if total_code_replacements > 0:
                await session.commit()
                logger.info(
                    "Batch cleanup: code-replaced %d CJK term(s) across %d chapters before LLM pass",
                    total_code_replacements, len(chapters),
                )

            fragments: list[CJKFragment] = []
            for chapter in chapters:
                fragments.extend(
                    extract_cjk_fragments(
                        chapter_id=chapter.id,
                        chapter_number=chapter.chapter_number,
                        text=chapter.translated_content or "",
                        field_name="body",
                    )
                )
                fragments.extend(
                    extract_cjk_fragments(
                        chapter_id=chapter.id,
                        chapter_number=chapter.chapter_number,
                        text=chapter.summary or "",
                        field_name="summary",
                    )
                )

            if not fragments:
                return 0

            logger.info(
                "Batch cleanup: %d CJK fragments remain across %d chapters after code cleanup",
                len(fragments),
                len(chapters),
            )

            prompt = build_batch_cleanup_prompt(fragments)
            try:
                await rate_limiter.acquire(prompt.estimated_tokens)
                cleanup_timeout = self.config.translation.cleanup_timeout_seconds
                result = await asyncio.wait_for(
                    llm.translate(
                        prompt.messages,
                        temperature=self.config.translation.refine_temperature,
                    ),
                    timeout=cleanup_timeout,
                )
                if result.rate_limit_headers:
                    rate_limiter.update_from_headers(result.rate_limit_headers)
                actual_tokens = result.tokens_input + result.tokens_output
                rate_limiter.report_actual_usage(actual_tokens, prompt.estimated_tokens)
            except asyncio.TimeoutError:
                logger.warning(
                    "Batch cleanup timed out after %.0fs; falling back to per-chapter cleanup",
                    self.config.translation.cleanup_timeout_seconds,
                )
                cleaned = await self._fallback_per_chapter_cleanup(chapters, llm, rate_limiter)
                await session.commit()
                return cleaned
            except Exception:
                logger.exception("Batch cleanup API call failed; falling back to per-chapter cleanup")
                cleaned = await self._fallback_per_chapter_cleanup(chapters, llm, rate_limiter)
                await session.commit()
                return cleaned

            raw_replacements = self._parse_batch_cleanup_response(result.raw_response)
            # Filter out hallucinated IDs not in the valid fragment set
            valid_ids = set(range(1, len(fragments) + 1))
            hallucinated = {k for k in raw_replacements if k not in valid_ids}
            if hallucinated:
                logger.warning(
                    "Batch cleanup response contained %d hallucinated ID(s): %s",
                    len(hallucinated),
                    sorted(hallucinated)[:10],
                )
            replacements = {k: v for k, v in raw_replacements.items() if k in valid_ids}
            if not replacements:
                logger.warning("Batch cleanup response had no usable replacements; falling back")
                cleaned = await self._fallback_per_chapter_cleanup(chapters, llm, rate_limiter)
                await session.commit()
                return cleaned

            chapters_by_id = {chapter.id: chapter for chapter in chapters}
            # Group replacements by (chapter_id, field) and keep fragment position.
            by_chapter_field: dict[tuple[int, str], list[tuple[CJKFragment, str]]] = {}
            for frag_id, fragment in enumerate(fragments, start=1):
                english = replacements.get(frag_id)
                if not english:
                    continue
                key = (fragment.chapter_id, fragment.field)
                by_chapter_field.setdefault(key, []).append((fragment, english))

            if not by_chapter_field:
                logger.warning("Batch cleanup produced no fragment matches; falling back")
                cleaned = await self._fallback_per_chapter_cleanup(chapters, llm, rate_limiter)
                await session.commit()
                return cleaned

            improved_chapters: list[Chapter] = []
            affected_chapter_ids = {cid for cid, _ in by_chapter_field}
            for chapter_id in affected_chapter_ids:
                chapter = chapters_by_id.get(chapter_id)
                if chapter is None:
                    continue

                before_text = chapter.translated_content or ""
                before_summary = chapter.summary or ""

                body_replacements = by_chapter_field.get((chapter_id, "body"), [])
                summary_replacements = by_chapter_field.get((chapter_id, "summary"), [])

                body_text = before_text
                for fragment, replacement in sorted(
                    body_replacements,
                    key=lambda item: item[0].position,
                    reverse=True,
                ):
                    body_text = self._replace_fragment_at_position(
                        body_text, fragment.fragment, fragment.position, replacement,
                    )

                summary_text = before_summary
                for fragment, replacement in sorted(
                    summary_replacements,
                    key=lambda item: item[0].position,
                    reverse=True,
                ):
                    summary_text = self._replace_fragment_at_position(
                        summary_text, fragment.fragment, fragment.position, replacement,
                    )

                before_count = TranslationWorker._count_cjk_chars(f"{before_text}\n{before_summary}")
                after_count = TranslationWorker._count_cjk_chars(f"{body_text}\n{summary_text}")
                if after_count <= before_count:
                    chapter.translated_content = body_text
                    chapter.summary = summary_text
                if after_count < before_count:
                    improved_chapters.append(chapter)

            if improved_chapters:
                batch_cost = compute_cost(
                    result.cache_hit_tokens,
                    result.cache_miss_tokens,
                    result.tokens_output,
                    model=result.model or "",
                )
                cost_share = batch_cost / len(improved_chapters)
                for chapter in improved_chapters:
                    chapter.translation_cost_usd = (chapter.translation_cost_usd or 0.0) + cost_share

            unresolved = [
                chapter for chapter in chapters
                if TranslationWorker._contains_cjk(
                    f"{chapter.translated_content or ''}\n{chapter.summary or ''}"
                )
            ]
            cleaned_total = len(improved_chapters)
            if unresolved:
                logger.warning(
                    "Batch cleanup left %d chapter(s) with residual CJK; running fallback",
                    len(unresolved),
                )
                cleaned_total += await self._fallback_per_chapter_cleanup(
                    unresolved,
                    llm,
                    rate_limiter,
                )

            await session.commit()
            return cleaned_total

    async def _build_parallel_context_for_chunk(
        self,
        novel_id: int,
        chunk: list[Chapter],
        summary_window: int,
        fallback_summary: str,
    ) -> dict[int, str]:
        """Build best-available context per chapter for parallel translation.

        Uses chapter summaries strictly before each chapter number.
        """
        if not chunk:
            return {}
        if summary_window <= 0:
            return {ch.id: fallback_summary for ch in chunk}

        max_chapter_num = max(ch.chapter_number for ch in chunk)
        async with self.session_factory() as session:
            # Include summaries from any source (pre-generated or translation-produced)
            result = await session.execute(
                select(Chapter.chapter_number, Chapter.summary)
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.summary != "",
                    Chapter.chapter_number < max_chapter_num,
                )
                .order_by(Chapter.chapter_number.asc())
            )
            translated_rows = list(result.all())

        contexts: dict[int, str] = {}
        history: list[str] = []
        row_idx = 0
        sorted_chunk = sorted(chunk, key=lambda ch: ch.chapter_number)

        for chapter in sorted_chunk:
            while row_idx < len(translated_rows) and translated_rows[row_idx][0] < chapter.chapter_number:
                summary = (translated_rows[row_idx][1] or "").strip()
                if summary:
                    history.append(summary)
                row_idx += 1

            window = history[-summary_window:]
            if window:
                contexts[chapter.id] = "\n\n".join(window)
            else:
                contexts[chapter.id] = fallback_summary

        return contexts

    async def _build_parallel_arc_context_for_chunk(
        self,
        novel_id: int,
        chunk: list[Chapter],
    ) -> dict[int, str]:
        """Resolve arc text only (no metadata) per chapter for compatibility."""
        contexts_meta = await self._build_parallel_arc_context_meta_for_chunk(novel_id, chunk)
        return {chapter_id: value[0] for chapter_id, value in contexts_meta.items()}

    async def _build_parallel_arc_context_meta_for_chunk(
        self,
        novel_id: int,
        chunk: list[Chapter],
    ) -> dict[int, tuple[str, int]]:
        """Resolve arc context per chapter as (summary, boundary_chapter)."""
        if not chunk:
            return {}

        async with self.session_factory() as session:
            rows = await session.execute(
                select(ArcSummary.up_to_chapter, ArcSummary.summary)
                .where(
                    ArcSummary.novel_id == novel_id,
                    ArcSummary.summary != "",
                )
                .order_by(ArcSummary.up_to_chapter.asc())
            )
            snapshots = [(row[0], row[1]) for row in rows.all()]
            novel = await session.get(Novel, novel_id)

        contexts: dict[int, tuple[str, int]] = {}
        interval = max(1, self.config.translation.arc_summary_interval)
        if not snapshots:
            for chapter in chunk:
                contexts[chapter.id] = self._safe_legacy_arc_context_for_chapter(
                    novel,
                    chapter.chapter_number,
                )
            return contexts

        boundaries = [up_to for up_to, _summary in snapshots]
        summary_by_boundary = {up_to: summary for up_to, summary in snapshots}
        from bisect import bisect_right

        for chapter in chunk:
            if chapter.chapter_number < interval:
                raw = ""
                boundary = 0
            else:
                idx = bisect_right(boundaries, chapter.chapter_number) - 1
                if idx >= 0:
                    raw = summary_by_boundary.get(boundaries[idx], "")
                    boundary = int(boundaries[idx])
                else:
                    raw, boundary = self._safe_legacy_arc_context_for_chapter(
                        novel,
                        chapter.chapter_number,
                    )
            trimmed = self._trim_text_to_token_budget(raw or "", self._ARC_PREV_SUMMARY_MAX_TOKENS)
            contexts[chapter.id] = (trimmed, boundary if trimmed else 0)

        return contexts

    # ------------------------------------------------------------------
    # RPM-paced parallel translation (no workers, mirrors extraction)
    # ------------------------------------------------------------------

    async def _translate_parallel_rpm(
        self,
        novel_id: int,
        chapters: list[Chapter],
        provider_name: str,
        rpm_limit: int,
        scanner: GlossaryScanner,
        glossary_budget: int,
        max_source_tokens: int,
        novel_metadata: str,
        examples: list,
        genre_profile,
        summary_window: int,
        fallback_summary: str,
        total_for_progress: int,
        completed_offset: int,
    ) -> int:
        """Translate chapters with RPM-paced parallelism.

        Same pattern as extraction stage-2: prep outside semaphore,
        only rl.acquire + LLM call inside.  Returns count of completed.
        """
        from src.modules.glossary.prompt_builder import build_translation_prompt
        from src.modules.glossary.scanner import build_stable_glossary
        from src.modules.postprocess.title_tools import choose_display_number

        if not chapters:
            return 0

        # ── 1. Preload glossary + stable prefix once ──
        async with self.session_factory() as sess:
            novel = await sess.get(Novel, novel_id)
            glossary = list(
                (await sess.execute(
                    select(GlossaryEntry).where(GlossaryEntry.novel_id == novel_id)
                )).scalars().all()
            )
            corpus_text = "".join(
                r for r in (await sess.execute(
                    select(Chapter.raw_content).where(
                        Chapter.novel_id == novel_id,
                        Chapter.raw_content != "",
                    )
                )).scalars() if r
            )

        stable_budget = glossary_budget // 2
        stable_text = build_stable_glossary(glossary, stable_budget, corpus_text=corpus_text)
        del corpus_text

        chapter_glossary_budget = max(glossary_budget - estimate_tokens(stable_text), glossary_budget // 4)

        # ── 2. Preload context / arc summaries ──
        context_by_chapter = await self._build_parallel_context_for_chunk(
            novel_id=novel_id,
            chunk=chapters,
            summary_window=summary_window,
            fallback_summary=fallback_summary,
        )
        arc_by_chapter = await self._build_parallel_arc_context_meta_for_chunk(
            novel_id=novel_id,
            chunk=chapters,
        )

        # ── 3. Build prompts for every chapter (outside semaphore) ──
        chapter_prompts: list[tuple[Chapter, list[dict], int, str]] = []
        for ch in chapters:
            raw = ch.raw_content or ""
            # Prepend original title so the model can translate it
            if ch.title_original and ch.title_original not in raw[:200]:
                raw = ch.title_original + "\n" + raw
            gloss_block = scanner.scan(
                source_text=raw,
                glossary=glossary,
                token_budget=chapter_glossary_budget,
                current_chapter=ch.chapter_number,
            )
            arc_summary_text, arc_boundary = arc_by_chapter.get(ch.id, ("", 0))
            arc_cov = self._format_arc_coverage_for_prompt(arc_boundary, ch.chapter_number)
            ctx = context_by_chapter.get(ch.id, fallback_summary)
            prompt_ch_num = choose_display_number(ch.chapter_number, ch.title_original or "")

            prompt = build_translation_prompt(
                source_text=raw,
                glossary_block=gloss_block,
                chapter_number=prompt_ch_num,
                novel_metadata=novel_metadata,
                previous_summary=ctx,
                examples=examples,
                stable_glossary_text=stable_text,
                arc_summary=arc_summary_text,
                arc_coverage=arc_cov,
                genre_profile=genre_profile,
            )
            chapter_prompts.append((ch, prompt.messages, prompt.estimated_tokens, gloss_block))

        # ── 4. Shared provider, simple interval dispatch ──
        shared_llm = self._create_llm(provider_name)
        interval = 60.0 / rpm_limit  # seconds between requests
        progress_lock = asyncio.Lock()
        completed_count = 0

        logger.info(
            "Starting parallel phase (rpm mode): %d chapters, rpm %d, interval %.2fs",
            len(chapter_prompts), rpm_limit, interval,
        )

        # ── 5. Queue-based dispatch: one request per interval, retries go to back of queue ──
        _MAX_RETRIES = self.config.pipeline.retry_max
        dispatch_queue: asyncio.Queue[tuple[Chapter, list[dict], int]] = asyncio.Queue()
        for ch, msgs, _est, _gb in chapter_prompts:
            dispatch_queue.put_nowait((ch, msgs, 0))  # (chapter, messages, attempt)

        async def _translate_one(
            chapter: Chapter,
            messages: list[dict],
            attempt: int,
        ):
            nonlocal completed_count
            if self._shutdown.is_set():
                return

            # Single LLM attempt — on failure, re-queue to back
            result = None
            try:
                result = await shared_llm.translate(messages)
            except Exception as e:
                if attempt < _MAX_RETRIES:
                    logger.warning(
                        "RPM ch %d: error (attempt %d/%d): %s — re-queued",
                        chapter.chapter_number, attempt + 1, _MAX_RETRIES + 1, e,
                    )
                    await dispatch_queue.put((chapter, messages, attempt + 1))
                    return
                else:
                    logger.error("RPM ch %d: all retries exhausted: %s", chapter.chapter_number, e)

            # Persist result
            async with self.session_factory() as sess:
                ch = await sess.get(Chapter, chapter.id)
                if not ch:
                    return

                if result and result.body:
                    ch.translated_content = result.body
                    ch.status = ChapterStatus.TRANSLATED
                    ch.title_translated = result.title or ""
                    ch.token_count_source = result.tokens_input
                    ch.token_count_target = result.tokens_output
                    ch.translation_model = result.model or ""
                    ch.translation_duration_ms = result.duration_ms
                    ch.cache_hit_tokens = result.cache_hit_tokens
                    ch.cache_miss_tokens = result.cache_miss_tokens
                    ch.translation_cost_usd = compute_cost(
                        result.cache_hit_tokens, result.cache_miss_tokens,
                        result.tokens_output, model=result.model or "",
                    )
                    ch.error_message = ""
                    logger.info(
                        "RPM ch %d done (%d→%d tokens, %dms, $%.4f)",
                        chapter.chapter_number,
                        result.tokens_input, result.tokens_output,
                        result.duration_ms, ch.translation_cost_usd,
                    )
                else:
                    ch.status = ChapterStatus.ERROR
                    ch.error_message = "Translation failed after all retries"

                await sess.commit()

            async with progress_lock:
                completed_count += 1
                await bus.emit(
                    PIPELINE_PROGRESS,
                    novel_id=novel_id,
                    completed=completed_offset + completed_count,
                    total=total_for_progress,
                    pct=(completed_offset + completed_count) / total_for_progress,
                )

        # Dispatch one request per interval from queue. Retries land at the back
        # so they're paced identically — no extra requests outside the rhythm.
        # Loop keeps running until queue is empty AND all in-flight tasks are done.
        tasks: set[asyncio.Task] = set()
        while not self._shutdown.is_set():
            # Drain completed tasks
            done = {t for t in tasks if t.done()}
            tasks -= done

            # Try to get next item (may be a retry that just landed)
            try:
                ch, msgs, attempt = dispatch_queue.get_nowait()
            except asyncio.QueueEmpty:
                if not tasks:
                    break  # queue empty + no in-flight = done
                # Wait a bit for in-flight tasks to finish and possibly re-queue
                await asyncio.sleep(interval)
                continue

            tasks.add(asyncio.create_task(_translate_one(ch, msgs, attempt)))
            await asyncio.sleep(interval)

        # Wait for any remaining in-flight tasks
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        logger.info("RPM mode: completed %d/%d chapters", completed_count, len(chapters))
        return completed_count

    @staticmethod
    def _infer_first_seen_chapter(chapter_label: int | str | None) -> int:
        if isinstance(chapter_label, int):
            return chapter_label if chapter_label > 0 else 0

        if isinstance(chapter_label, str):
            head = chapter_label.split("-", 1)[0].strip()
            if head.isdigit():
                return int(head)
            for token in chapter_label.replace(":", " ").split():
                if token.isdigit():
                    return int(token)

        return 0

    async def _persist_extracted_terms(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        novel_id: int,
        terms: list[dict],
        chapter_label: int | str | None = None,
    ) -> int:
        """Deduplicate and persist extracted glossary terms, then bump version.

        Returns the number of new terms actually inserted.
        """
        inserted = 0
        default_first_seen = self._infer_first_seen_chapter(chapter_label)
        async with session_factory() as session:
            for term_data in terms:
                source = term_data.get("source", "").strip()
                suggested = term_data.get("suggested", "").strip()
                if not source or not suggested:
                    continue

                # Skip if already exists
                existing = await session.execute(
                    select(GlossaryEntry).where(
                        GlossaryEntry.novel_id == novel_id,
                        GlossaryEntry.source_term == source,
                    )
                )
                if existing.scalar_one_or_none():
                    continue

                cat_str = term_data.get("category", "other").lower()
                try:
                    category = GlossaryCategory(cat_str)
                except ValueError:
                    category = GlossaryCategory.OTHER

                raw_first_seen = term_data.get("first_seen_chapter", 0)
                try:
                    term_first_seen = int(raw_first_seen)
                except (TypeError, ValueError):
                    term_first_seen = 0
                if term_first_seen <= 0:
                    term_first_seen = default_first_seen

                extraction_stage = str(term_data.get("_extraction_stage", "")).strip()
                extraction_provider = str(term_data.get("_extraction_provider", "")).strip()
                extraction_model = str(term_data.get("_extraction_model", "")).strip()

                entry = GlossaryEntry(
                    novel_id=novel_id,
                    source_term=source,
                    target_term=suggested,
                    category=category,
                    context_note=term_data.get("context", ""),
                    pinyin=term_data.get("pinyin", ""),
                    first_seen_chapter=term_first_seen,
                    auto_extracted=True,
                    confidence=term_data.get("_confidence", 0.7),
                    extraction_stage=extraction_stage,
                    extraction_provider=extraction_provider,
                    extraction_model=extraction_model,
                    corpus_frequency=term_data.get("_corpus_frequency", 0),
                )
                session.add(entry)
                inserted += 1
            await session.commit()

        if inserted > 0:
            # Bump glossary version only when new terms were inserted.
            async with session_factory() as session:
                novel = await session.get(Novel, novel_id)
                if novel:
                    novel.glossary_version = (novel.glossary_version or 0) + 1
                    await session.commit()
            label = f" (chapter {chapter_label})" if chapter_label else ""
            logger.info("Persisted %d new glossary terms%s", inserted, label)

        return inserted

    @staticmethod
    async def _mark_chapters_extracted(
        session_factory: async_sessionmaker[AsyncSession],
        chapter_ids: list[int],
        errors: list[tuple[int, int, str]] | None = None,
    ) -> None:
        """Flag chapters as having completed glossary extraction.

        When errors is provided, only chapters NOT in the error list are marked
        as glossary_extracted=True. Failed chapters get their extraction_error
        set (and glossary_extracted remains False so they auto-retry).
        """
        if not chapter_ids:
            return

        failed_ids: set[int] = set()
        if errors:
            failed_ids = {ch_id for ch_id, _, _ in errors}

        successful_ids = [cid for cid in chapter_ids if cid not in failed_ids]

        async with session_factory() as session:
            if successful_ids:
                await session.execute(
                    update(Chapter)
                    .where(Chapter.id.in_(successful_ids))
                    .values(glossary_extracted=True, extraction_error="")
                )
            for ch_id, _ch_num, reason in (errors or []):
                await session.execute(
                    update(Chapter)
                    .where(Chapter.id == ch_id)
                    .values(extraction_error=reason)
                )
            await session.commit()

    def _create_extractor(
        self,
        fallback_llm: AbstractLLM,
        fallback_rl: DualRateLimiter,
        genre_profile: "GenreProfile | None" = None,
        mode_override: str | None = None,
    ) -> ExtractionWorker:
        """Create an ExtractionWorker using the configured extraction mode."""
        extraction_mode = mode_override or self.config.glossary.extraction_mode

        if extraction_mode == "single_smart":
            smart_tiers = self.config.glossary.smart_extract_tiers
            available = set(self.config.api.keys())
            smart_available = any(
                self.circuit_breaker.resolve(tier, available)
                for tier in smart_tiers
            ) if smart_tiers else False
            if smart_tiers and smart_available:
                logger.info("Smart extraction: tiers=%s", smart_tiers)
                return ExtractionWorker(
                    llm=fallback_llm,
                    rate_limiter=fallback_rl,
                    session_factory=self.session_factory,
                    token_budget=self.config.glossary.extraction_token_budget,
                    stage1_temperature=self.config.glossary.stage1_temperature,
                    stage2_temperature=self.config.glossary.stage2_temperature,
                    mode="single_smart",
                    tiers=smart_tiers,
                    circuit_breaker=self.circuit_breaker,
                    api_config=self.config.api,
                    llm_factory=self._create_llm,
                    rl_factory=self._create_rate_limiter,
                    concurrency=self.config.glossary.extraction_concurrency,
                    genre_profile=genre_profile,
                    chapters_per_batch=self.config.glossary.smart_extract_chapters_per_batch,
                )
            else:
                logger.warning(
                    "Smart extraction configured but no providers in tiers (%s); "
                    "falling back to two_stage",
                    smart_tiers,
                )
                extraction_mode = "two_stage"

        if extraction_mode == "two_stage":
            s1_tiers = self.config.glossary.stage1_tiers
            s2_tiers = self.config.glossary.stage2_tiers
            # Check if at least one provider in any tier is available
            available = set(self.config.api.keys())
            s1_available = any(
                self.circuit_breaker.resolve(tier, available)
                for tier in s1_tiers
            ) if s1_tiers else False
            s2_available = any(
                self.circuit_breaker.resolve(tier, available)
                for tier in s2_tiers
            ) if s2_tiers else False
            if s1_tiers and s2_tiers and s1_available and s2_available:
                logger.info(
                    "Two-stage extraction: stage1 tiers=%s, stage2 tiers=%s",
                    s1_tiers, s2_tiers,
                )
                return ExtractionWorker(
                    llm=fallback_llm,
                    rate_limiter=fallback_rl,
                    session_factory=self.session_factory,
                    token_budget=self.config.glossary.extraction_token_budget,
                    stage1_temperature=self.config.glossary.stage1_temperature,
                    stage2_temperature=self.config.glossary.stage2_temperature,
                    mode="two_stage",
                    tiers=s1_tiers,
                    stage2_tiers=s2_tiers,
                    circuit_breaker=self.circuit_breaker,
                    api_config=self.config.api,
                    llm_factory=self._create_llm,
                    rl_factory=self._create_rate_limiter,
                    concurrency=self.config.glossary.extraction_concurrency,
                    stage2_batch_size=50,
                    genre_profile=genre_profile,
                )
            else:
                logger.warning(
                    "Two-stage extraction configured but no providers in tiers "
                    "(s1=%s, s2=%s); falling back to single-pass",
                    s1_tiers, s2_tiers,
                )

        # Single-pass fallback
        return ExtractionWorker(
            llm=fallback_llm,
            rate_limiter=fallback_rl,
            session_factory=self.session_factory,
            token_budget=self.config.glossary.extraction_token_budget,
            stage1_temperature=self.config.glossary.stage1_temperature,
            stage2_temperature=self.config.glossary.stage2_temperature,
            mode="single",
            genre_profile=genre_profile,
        )

    async def extract_glossary(
        self, novel_id: int, max_chapters: int | None = None,
        mode_override: str | None = None,
    ) -> list[dict]:
        """Run glossary seed extraction on the first N chapters."""
        extraction_llm, extraction_rl, extraction_provider = self._create_llm_for_role("extraction")
        if extraction_provider != self.config.translation.routing.default:
            logger.info("Extraction routed to provider: %s", extraction_provider)

        # Resolve genre profile for extraction prompts
        genre_profile: GenreProfile | None = None
        async with self.session_factory() as session:
            novel = await session.get(Novel, novel_id)
            if novel:
                genre_profile = resolve_profile(
                    genre_profile_override=novel.genre_profile,
                    genre_translated=novel.genre_translated,
                )

        extractor = self._create_extractor(
            extraction_llm, extraction_rl, genre_profile=genre_profile,
            mode_override=mode_override,
        )

        effective_mode = mode_override or self.config.glossary.extraction_mode
        is_smart = effective_mode == "single_smart" and extractor.mode == "single_smart"

        # Smart mode processes all chapters (no seed concept); two_stage uses seed_chapters
        chapter_limit = max_chapters if max_chapters else (
            None if is_smart else self.config.glossary.seed_chapters
        )

        async with self.session_factory() as session:
            query = (
                select(Chapter.id)
                .where(Chapter.novel_id == novel_id, Chapter.raw_content != "")
            )
            # Resume support: skip already-extracted chapters
            if is_smart:
                query = query.where(Chapter.glossary_extracted == False)  # noqa: E712
            query = query.order_by(Chapter.chapter_number)
            if chapter_limit:
                query = query.limit(chapter_limit)
            result = await session.execute(query)
            chapter_ids = [row[0] for row in result.all()]

        if not chapter_ids:
            logger.info("No chapters to extract (all done or no content)")
            return []

        logger.info("Extracting glossary from %d chapters (smart=%s)", len(chapter_ids), is_smart)

        await bus.emit(
            EXTRACTION_PROGRESS,
            novel_id=novel_id,
            chunk=0,
            total_chunks=1,
        )

        terms, ok_ids = await extractor.extract_from_chapters(novel_id, chapter_ids)

        if is_smart:
            # Persist raw terms + mark chapters incrementally survived in
            # _smart_extract; do final merge → glossary here.
            new_raw = await self._persist_raw_terms(
                novel_id, terms,
                provider="",
                model="",
            )
            logger.info("Smart extract: %d raw terms persisted", new_raw)

            # Mark chapters (successes + failures)
            await self._mark_chapters_extracted(
                self.session_factory, chapter_ids,
                errors=extractor.failed_chapters,
            )

            merged = await self._merge_extracted_terms(novel_id)
            await self._persist_extracted_terms(self.session_factory, novel_id, merged)
            result_terms = merged
        else:
            await self._persist_extracted_terms(self.session_factory, novel_id, terms)
            await self._mark_chapters_extracted(
                self.session_factory, chapter_ids,
                errors=extractor.failed_chapters,
            )
            result_terms = terms

        await bus.emit(
            EXTRACTION_PROGRESS,
            novel_id=novel_id,
            chunk=1,
            total_chunks=1,
        )

        if extractor.failed_chapters:
            logger.warning(
                "Extraction completed with %d failed chapter(s):",
                len(extractor.failed_chapters),
            )
            for ch_id, ch_num, reason in extractor.failed_chapters:
                logger.warning("  chapter %d (id=%d): %s", ch_num, ch_id, reason)

        logger.info("Extracted and stored %d glossary terms", len(result_terms))
        return result_terms

    async def extract_stage1(
        self, novel_id: int, max_chapters: int | None = None,
        mode_override: str | None = None,
    ) -> int:
        """Run stage-1 scan only — persist raw terms without refinement.

        Returns the count of new raw terms persisted.
        """
        extraction_llm, extraction_rl, extraction_provider = self._create_llm_for_role("extraction")
        if extraction_provider != self.config.translation.routing.default:
            logger.info("Extraction routed to provider: %s", extraction_provider)

        # Resolve genre profile for smart extract mode
        genre_profile: GenreProfile | None = None
        if (mode_override or self.config.glossary.extraction_mode) == "single_smart":
            async with self.session_factory() as session:
                novel = await session.get(Novel, novel_id)
                if novel:
                    genre_profile = resolve_profile(
                        genre_profile_override=novel.genre_profile,
                        genre_translated=novel.genre_translated,
                    )

        extractor = self._create_extractor(
            extraction_llm, extraction_rl, genre_profile=genre_profile,
            mode_override=mode_override,
        )

        seed_count = max_chapters or self.config.glossary.seed_chapters

        async with self.session_factory() as session:
            result = await session.execute(
                select(Chapter.id)
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.raw_content != "",
                    Chapter.glossary_extracted == False,  # noqa: E712
                )
                .order_by(Chapter.chapter_number)
                .limit(seed_count)
            )
            chapter_ids = [row[0] for row in result.all()]

        if not chapter_ids:
            logger.info("No unscanned chapters for stage-1 extraction")
            return 0

        logger.info("Stage-1 scan: %d chapters", len(chapter_ids))

        await bus.emit(
            EXTRACTION_STAGE1_PROGRESS,
            novel_id=novel_id, scanned=0, total=len(chapter_ids),
        )

        raw_terms, ok_ids = await extractor.stage1_only(chapter_ids)

        # Persist raw terms
        new_count = await self._persist_raw_terms(
            novel_id, raw_terms,
            provider=extraction_provider,
            model=str(getattr(extraction_llm, "model", "") or ""),
        )

        # Mark chapters as extracted
        await self._mark_chapters_extracted(
            self.session_factory, chapter_ids,
            errors=extractor.failed_chapters,
        )

        await bus.emit(
            EXTRACTION_STAGE1_PROGRESS,
            novel_id=novel_id, scanned=len(chapter_ids), total=len(chapter_ids),
        )

        if extractor.failed_chapters:
            logger.warning(
                "Stage-1 completed with %d failed chapter(s)",
                len(extractor.failed_chapters),
            )

        logger.info(
            "Stage-1 complete: %d raw terms persisted (%d unique from %d chapters)",
            new_count, len(raw_terms), len(chapter_ids),
        )
        return new_count

    async def extract_stage2(self, novel_id: int, max_terms: int | None = None) -> list[dict]:
        """Run stage-2 refinement on previously collected raw terms.

        Loads all RawExtractionTerm rows (or up to *max_terms*), refines via
        LLM, and persists to the glossary. Returns the refined terms.
        """
        extraction_llm, extraction_rl, extraction_provider = self._create_llm_for_role("extraction")
        if extraction_provider != self.config.translation.routing.default:
            logger.info("Extraction routed to provider: %s", extraction_provider)
        extractor = self._create_extractor(extraction_llm, extraction_rl)

        raw_terms = await self._load_raw_terms(novel_id)
        raw_terms = _sort_raw_terms(raw_terms)
        if max_terms and len(raw_terms) > max_terms:
            raw_terms = raw_terms[:max_terms]
        if not raw_terms:
            logger.info("No raw terms found for stage-2 refinement")
            return []

        logger.info("Stage-2 refine: %d raw terms", len(raw_terms))

        await bus.emit(
            EXTRACTION_STAGE2_PROGRESS,
            novel_id=novel_id, refined=0, total=len(raw_terms),
        )

        persisted_count = 0

        async def _persist_batch(batch_terms: list[dict]) -> None:
            nonlocal persisted_count
            await self._persist_extracted_terms(
                self.session_factory, novel_id, batch_terms,
            )
            persisted_count += len(batch_terms)

        refined = await extractor.stage2_only(raw_terms, on_batch_done=_persist_batch)

        await bus.emit(
            EXTRACTION_STAGE2_PROGRESS,
            novel_id=novel_id, refined=len(refined), total=len(raw_terms),
        )

        logger.info(
            "Stage-2 complete: %d refined terms from %d raw (%d persisted incrementally)",
            len(refined), len(raw_terms), persisted_count,
        )
        return refined

    async def refine_glossary(
        self,
        novel_id: int,
        min_frequency: int = 50,
        batch_size: int = 15,
        dry_run: bool = False,
    ) -> dict:
        """Quality-review glossary entries using corpus-sampled context.

        Loads existing GlossaryEntry records, computes corpus frequency,
        selects candidates (high-freq, conflicting, or unreviewed), samples
        sentence windows from the novel text, and sends batches to a thinking
        model for verification/correction.

        Works on any glossary regardless of extraction mode (smart or two_stage).
        """
        from src.modules.glossary.corpus_sampler import sample_sentence_windows
        from src.modules.glossary.genre_profiles import resolve_profile
        from src.modules.glossary.prompt_builder import build_quality_review_prompt

        # Load all glossary entries for this novel
        async with self.session_factory() as session:
            result = await session.execute(
                select(GlossaryEntry)
                .where(GlossaryEntry.novel_id == novel_id)
                .order_by(GlossaryEntry.corpus_frequency.desc())
            )
            entries = list(result.scalars().all())

        if not entries:
            logger.info("No glossary entries to refine")
            return {"total_candidates": 0, "reviewed": 0, "corrected": 0}

        # Load chapters for corpus frequency + sentence sampling
        async with self.session_factory() as session:
            result = await session.execute(
                select(Chapter.chapter_number, Chapter.raw_content)
                .where(Chapter.novel_id == novel_id, Chapter.raw_content != "")
                .order_by(Chapter.chapter_number)
            )
            chapters = [(row[0], row[1]) for row in result.all()]

        corpus_text = "".join(content for _, content in chapters)

        # Recompute corpus frequency for all entries
        freq_map: dict[str, int] = {}
        for entry in entries:
            freq = corpus_text.count(entry.source_term) if corpus_text else 0
            freq_map[entry.source_term] = freq

        # Update corpus_frequency in DB
        async with self.session_factory() as session:
            for entry in entries:
                freq = freq_map.get(entry.source_term, 0)
                if entry.corpus_frequency != freq:
                    await session.execute(
                        update(GlossaryEntry)
                        .where(GlossaryEntry.id == entry.id)
                        .values(corpus_frequency=freq)
                    )
            await session.commit()

        # Select candidates for review
        candidates = [
            e for e in entries
            if freq_map.get(e.source_term, 0) >= min_frequency
            and not e.reviewed
            and not e.locked
        ]

        if dry_run:
            sample = [
                {
                    "source_term": e.source_term,
                    "target_term": e.target_term,
                    "corpus_frequency": freq_map.get(e.source_term, 0),
                }
                for e in candidates[:50]
            ]
            return {
                "total_candidates": len(candidates),
                "sample": sample,
            }

        if not candidates:
            logger.info("No candidates qualify for review (min_freq=%d)", min_frequency)
            return {"total_candidates": 0, "reviewed": 0, "corrected": 0}

        # Resolve genre profile
        genre_profile = None
        async with self.session_factory() as session:
            novel = await session.get(Novel, novel_id)
            if novel:
                genre_profile = resolve_profile(
                    genre_profile_override=novel.genre_profile,
                    genre_translated=novel.genre_translated,
                )

        # Set up LLM for review (use refine_tiers or fall back to extraction provider)
        refine_tiers = self.config.glossary.refine_tiers
        num_samples = self.config.glossary.refine_context_sentences

        # Create LLM via extraction role (refine reuses extraction routing)
        refine_llm, refine_rl, refine_provider = self._create_llm_for_role("extraction")

        logger.info(
            "Quality review: %d candidates (min_freq=%d), batch_size=%d, provider=%s",
            len(candidates), min_frequency, batch_size, refine_provider,
        )

        # Process in batches — all fired in parallel, RPM-gated
        reviewed = 0
        corrected = 0
        batches = [
            candidates[i:i + batch_size]
            for i in range(0, len(candidates), batch_size)
        ]
        total_batches = len(batches)

        # Resolve provider + rate limiter for direct calls
        provider_name = None
        if refine_tiers:
            available = set(self.config.api.keys())
            for tier in refine_tiers:
                provider_name = self.circuit_breaker.resolve(tier, available)
                if provider_name:
                    break
        if not provider_name:
            provider_name = refine_provider
        llm = self._create_llm(provider_name)
        rl = self._create_rate_limiter(provider_name)

        RETRY_BACKOFF = [10.0, 30.0, 60.0]
        MAX_RETRIES = 3

        # Pre-build prompts (sentence sampling is CPU-bound, do it upfront)
        batch_prompts = []
        for batch in batches:
            term_dicts = []
            for entry in batch:
                windows = sample_sentence_windows(
                    entry.source_term, chapters, num_samples=num_samples,
                )
                term_dicts.append({
                    "source_term": entry.source_term,
                    "target_term": entry.target_term,
                    "category": entry.category.value if hasattr(entry.category, "value") else str(entry.category),
                    "context_note": entry.context_note or "",
                    "sample_sentences": [w.text for w in windows],
                })
            batch_prompts.append(
                build_quality_review_prompt(term_dicts, genre_profile=genre_profile)
            )

        logger.info("Quality review: %d batches, RPM-gated via %s", total_batches, provider_name)

        async def review_one(batch_idx: int) -> tuple[int, int, int]:
            """Returns (reviewed_count, corrected_count, dropped_count)."""
            batch = batches[batch_idx]
            prompt = batch_prompts[batch_idx]

            for attempt in range(MAX_RETRIES + 1):
                try:
                    await rl.acquire(prompt.estimated_tokens)
                    logger.info(
                        "Quality review batch %d/%d started (~%d tok)%s",
                        batch_idx + 1, total_batches, prompt.estimated_tokens,
                        f" (retry {attempt})" if attempt else "",
                    )
                    result = await llm.extract_terms(
                        prompt.messages, temperature=self.config.glossary.stage2_temperature,
                    )
                    result_text = result.raw_response
                    break
                except Exception as e:
                    if attempt < MAX_RETRIES:
                        wait = RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)]
                        logger.warning(
                            "Quality review batch %d/%d failed (attempt %d): %s — retrying in %.0fs",
                            batch_idx + 1, total_batches, attempt + 1, e, wait,
                        )
                        await asyncio.sleep(wait)
                    else:
                        logger.error(
                            "Quality review batch %d/%d failed after %d retries: %s",
                            batch_idx + 1, total_batches, MAX_RETRIES, e,
                        )
                        return 0, 0, 0
            else:
                return 0, 0, 0

            if not result_text:
                logger.warning("Quality review batch %d/%d: empty response", batch_idx + 1, total_batches)
                return 0, 0, 0

            reviews = self._parse_review_response(result_text, len(batch))
            if not reviews:
                logger.warning("Quality review batch %d/%d: failed to parse", batch_idx + 1, total_batches)
                return 0, 0, 0

            # Apply corrections immediately (per-batch persistence)
            batch_reviewed = 0
            batch_corrected = 0
            batch_dropped = 0
            async with self.session_factory() as session:
                for entry, review in zip(batch, reviews):
                    batch_reviewed += 1

                    # DROP: model says this term doesn't belong in the glossary
                    if not review.get("keep", True):
                        await session.execute(
                            delete(GlossaryEntry)
                            .where(GlossaryEntry.id == entry.id)
                        )
                        batch_dropped += 1
                        continue

                    updates: dict = {
                        "reviewed": True,
                        "review_provider": provider_name,
                    }
                    if not review.get("confirmed", True):
                        if review.get("suggested"):
                            updates["target_term"] = review["suggested"]
                            batch_corrected += 1
                        if review.get("category"):
                            try:
                                updates["category"] = GlossaryCategory(review["category"].lower())
                            except ValueError:
                                pass
                        if review.get("context"):
                            updates["context_note"] = review["context"]

                    await session.execute(
                        update(GlossaryEntry)
                        .where(GlossaryEntry.id == entry.id)
                        .values(**updates)
                    )
                await session.commit()

            logger.info(
                "Quality review batch %d/%d: %d reviewed, %d corrected, %d dropped",
                batch_idx + 1, total_batches, batch_reviewed, batch_corrected, batch_dropped,
            )
            return batch_reviewed, batch_corrected, batch_dropped

        # Fire all — RPM limiter paces them
        tasks = [review_one(i) for i in range(total_batches)]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        dropped = 0
        for result in results:
            if isinstance(result, BaseException):
                logger.warning("Quality review task failed: %s", result)
                continue
            r, c, d = result
            reviewed += r
            corrected += c
            dropped += d

        # Bump glossary version if any changes
        if corrected > 0 or dropped > 0:
            await self._bump_glossary_version_if_needed(novel_id)

        logger.info(
            "Quality review complete: %d reviewed, %d corrected, %d dropped out of %d candidates",
            reviewed, corrected, dropped, len(candidates),
        )
        return {
            "total_candidates": len(candidates),
            "reviewed": reviewed,
            "corrected": corrected,
            "dropped": dropped,
        }

    async def _call_refine_tiered(
        self,
        tiers: list[list[str]],
        messages: list[dict],
        estimated_tokens: int,
    ) -> str:
        """Call LLM for quality review using tiered cascade."""
        available = set(self.config.api.keys())
        for tier in tiers:
            provider_name = self.circuit_breaker.resolve(tier, available)
            if not provider_name:
                continue
            llm = self._create_llm(provider_name)
            rl = self._create_rate_limiter(provider_name)
            try:
                response = await llm.translate(messages, rate_limiter=rl)
                text = response.body if hasattr(response, "body") else (response.get("translation", "") if isinstance(response, dict) else str(response))
                if text:
                    return text
            except Exception as e:
                logger.warning("Refine tier provider %s failed: %s", provider_name, e)
                continue
        return ""

    @staticmethod
    def _parse_review_response(text: str, expected_count: int) -> list[dict]:
        """Parse JSON array response from quality review LLM."""
        # Strip markdown fences and thinking tags
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            # Remove first and last fence lines
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines)

        # Remove <think>...</think> blocks
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
        cleaned = cleaned.strip()

        try:
            result = json.loads(cleaned)
            if isinstance(result, list):
                return result[:expected_count]
        except json.JSONDecodeError:
            pass

        # Try to extract JSON array from the text
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group())
                if isinstance(result, list):
                    return result[:expected_count]
            except json.JSONDecodeError:
                pass

        return []

    async def _persist_raw_terms(
        self,
        novel_id: int,
        raw_terms: list[dict],
        provider: str = "",
        model: str = "",
    ) -> int:
        """Insert raw extraction terms with dedup by novel_id + source_term.

        Returns the count of newly inserted terms.
        """
        inserted = 0
        async with self.session_factory() as session:
            for term in raw_terms:
                source = (term.get("source") or "").strip()
                if not source:
                    continue

                chapter_num = int(term.get("chapter_number", 0) or 0)
                existing = await session.execute(
                    select(RawExtractionTerm).where(
                        RawExtractionTerm.novel_id == novel_id,
                        RawExtractionTerm.source_term == source,
                        RawExtractionTerm.chapter_number == chapter_num,
                    )
                )
                if existing.scalar_one_or_none():
                    continue

                is_smart = term.get("_extraction_stage") == "smart"
                context_raw = (term.get("context") or "").strip()
                entry = RawExtractionTerm(
                    novel_id=novel_id,
                    source_term=source,
                    # Smart mode returns English context; two_stage returns Chinese
                    context_zh="" if is_smart else context_raw,
                    chapter_number=chapter_num,
                    extraction_provider=term.get("extraction_provider") or provider,
                    extraction_model=term.get("extraction_model") or model,
                    # Smart extract fields (null for two_stage mode)
                    suggested=(term.get("suggested") or "").strip() or None,
                    category_suggested=(term.get("category") or "").strip() or None,
                    pinyin=(term.get("pinyin") or "").strip() or None,
                    context_en=context_raw if is_smart else None,
                )
                session.add(entry)
                inserted += 1

            await session.commit()
        return inserted

    async def _load_raw_terms(self, novel_id: int) -> list[dict]:
        """Load all raw extraction terms for a novel, ordered by chapter_number."""
        async with self.session_factory() as session:
            result = await session.execute(
                select(RawExtractionTerm)
                .where(RawExtractionTerm.novel_id == novel_id)
                .order_by(RawExtractionTerm.chapter_number)
            )
            rows = list(result.scalars().all())

        return [
            {"source": r.source_term, "context": r.context_zh}
            for r in rows
        ]

    async def _merge_extracted_terms(self, novel_id: int) -> list[dict]:
        """Merge smart-extracted RawExtractionTerm rows into consolidated glossary dicts.

        Pure deterministic logic — no LLM calls.
        Per unique source_term:
        - Translation consensus via majority vote
        - Category majority vote
        - Context aggregation (later chapters preferred for richer context)
        - Corpus frequency count
        - Auto-drop: phantom (freq 0) and likely hallucinations (1 chapter, <3 corpus freq)
        """
        from collections import Counter

        # Load all smart-extracted raw terms
        async with self.session_factory() as session:
            result = await session.execute(
                select(RawExtractionTerm)
                .where(
                    RawExtractionTerm.novel_id == novel_id,
                    RawExtractionTerm.suggested.isnot(None),
                )
                .order_by(RawExtractionTerm.chapter_number)
            )
            raw_rows = list(result.scalars().all())

        if not raw_rows:
            logger.info("Merge: no smart-extracted terms to merge")
            return []

        # Load corpus text for frequency counting
        async with self.session_factory() as session:
            result = await session.execute(
                select(Chapter.raw_content)
                .where(Chapter.novel_id == novel_id, Chapter.raw_content != "")
            )
            corpus_text = "".join(row[0] for row in result.all())

        # Group by source_term
        groups: dict[str, list[RawExtractionTerm]] = {}
        for row in raw_rows:
            groups.setdefault(row.source_term, []).append(row)

        merged: list[dict] = []
        dropped_phantom = 0
        dropped_hallucination = 0

        for source_term, rows in groups.items():
            chapter_frequency = len(rows)
            corpus_frequency = corpus_text.count(source_term) if corpus_text else 0

            # Auto-drop: phantom extraction (term never appears in text)
            if corpus_frequency == 0:
                dropped_phantom += 1
                continue

            # Auto-drop: likely hallucination (seen in 1 chapter, <3 corpus occurrences)
            if chapter_frequency == 1 and corpus_frequency < 3:
                dropped_hallucination += 1
                continue

            # Translation consensus (majority vote)
            translation_counts: Counter[str] = Counter()
            for r in rows:
                if r.suggested:
                    translation_counts[r.suggested.strip()] += 1

            if not translation_counts:
                continue

            total_votes = sum(translation_counts.values())
            best_translation, best_count = translation_counts.most_common(1)[0]
            consensus_ratio = best_count / total_votes if total_votes > 0 else 0
            translation_variance = 1.0 - consensus_ratio

            # Category majority vote
            category_counts: Counter[str] = Counter()
            for r in rows:
                if r.category_suggested:
                    category_counts[r.category_suggested.strip().lower()] += 1
            best_category = category_counts.most_common(1)[0][0] if category_counts else "other"

            # Context: prefer latest chapter's context (richer from character development)
            context_en = ""
            for r in reversed(rows):
                if r.context_en and r.context_en.strip():
                    context_en = r.context_en.strip()
                    break

            # Pinyin: first non-empty
            pinyin = ""
            for r in rows:
                if r.pinyin and r.pinyin.strip():
                    pinyin = r.pinyin.strip()
                    break

            # First seen chapter
            first_seen = min(r.chapter_number for r in rows if r.chapter_number > 0) if any(r.chapter_number > 0 for r in rows) else 0

            # Provider/model from the most common extraction
            provider = rows[0].extraction_provider or ""
            model = rows[0].extraction_model or ""

            # Confidence: based on consensus + frequency
            if consensus_ratio >= 0.8:
                confidence = 0.85
            elif consensus_ratio >= 0.5:
                confidence = 0.7
            else:
                confidence = 0.5

            merged.append({
                "source": source_term,
                "suggested": best_translation,
                "category": best_category,
                "context": context_en,
                "pinyin": pinyin,
                "first_seen_chapter": first_seen,
                "_extraction_stage": "smart_merged",
                "_extraction_provider": provider,
                "_extraction_model": model,
                # Metadata for GlossaryEntry
                "_corpus_frequency": corpus_frequency,
                "_confidence": confidence,
                "_translation_variance": translation_variance,
                "_chapter_frequency": chapter_frequency,
            })

        # Sort by corpus frequency descending (most important terms first)
        merged.sort(key=lambda t: t.get("_corpus_frequency", 0), reverse=True)

        logger.info(
            "Merge complete: %d terms from %d unique source terms "
            "(dropped %d phantom, %d hallucination)",
            len(merged), len(groups),
            dropped_phantom, dropped_hallucination,
        )
        return merged

    async def _bump_glossary_version_if_needed(self, novel_id: int) -> None:
        """Bump glossary version once after a chunk — centralized to avoid storms."""
        async with self.session_factory() as session:
            novel = await session.get(Novel, novel_id)
            if not novel:
                return
            novel.glossary_version = (novel.glossary_version or 0) + 1
            await session.commit()
            logger.debug(
                "Pipeline: bumped glossary version to %d for novel %d",
                novel.glossary_version, novel_id,
            )

    async def _maybe_generate_arc_summary(
        self,
        novel_id: int,
        completed_chapter: int,
        llm: AbstractLLM,
        rate_limiter: DualRateLimiter,
    ) -> None:
        """DEPRECATED: legacy runtime arc generation.

        Active translation now consumes pre-generated arc summaries only.
        """
        interval = self.config.translation.arc_summary_interval
        if interval <= 0:
            return

        async with self.session_factory() as session:
            novel = await session.get(Novel, novel_id)
            if not novel:
                return

            last_arc_chapter = novel.arc_summary_chapter or 0
            if completed_chapter - last_arc_chapter < interval:
                return

            # Gather chapter summaries since last arc summary
            result = await session.execute(
                select(Chapter.chapter_number, Chapter.summary)
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.summary != "",
                    Chapter.chapter_number > last_arc_chapter,
                    Chapter.chapter_number <= completed_chapter,
                )
                .order_by(Chapter.chapter_number.asc())
            )
            summaries = [(row[0], row[1]) for row in result.all()]

            if not summaries:
                return

            # Keep arc-summary prompts bounded: keep previous arc summary concise and
            # include only the newest chapter summaries that fit budget.
            previous_arc = self._trim_text_to_token_budget(
                novel.arc_summary or "",
                self._ARC_PREV_SUMMARY_MAX_TOKENS,
            )
            arc_prompt_budget = min(
                self._ARC_PROMPT_MAX_TOKENS,
                max(4_000, self.config.translation.max_context_tokens - 2_000),
            )
            summary_budget = min(
                self._ARC_CHAPTER_SUMMARIES_MAX_TOKENS,
                max(2_000, arc_prompt_budget - estimate_tokens(previous_arc) - 800),
            )
            summaries = self._select_recent_summaries_within_budget(summaries, summary_budget)
            if not summaries:
                return

            prompt = build_arc_summary_prompt(
                chapter_summaries=summaries,
                previous_arc_summary=previous_arc,
                up_to_chapter=completed_chapter,
            )

            # Defensive trim: if prompt still exceeds budget, keep shrinking oldest summaries.
            while prompt.estimated_tokens > arc_prompt_budget and len(summaries) > 1:
                summaries = summaries[1:]
                prompt = build_arc_summary_prompt(
                    chapter_summaries=summaries,
                    previous_arc_summary=previous_arc,
                    up_to_chapter=completed_chapter,
                )

            try:
                await rate_limiter.acquire(prompt.estimated_tokens)
                arc_result = await asyncio.wait_for(
                    llm.translate(
                        prompt.messages,
                        temperature=0.3,
                        max_tokens=min(
                            self.config.translation.max_output_tokens,
                            self._ARC_GENERATION_MAX_OUTPUT_TOKENS,
                        ),
                    ),
                    timeout=self.config.translation.cleanup_timeout_seconds,
                )
                if arc_result and arc_result.rate_limit_headers:
                    rate_limiter.update_from_headers(arc_result.rate_limit_headers)
                if arc_result:
                    actual_tokens = arc_result.tokens_input + arc_result.tokens_output
                    rate_limiter.report_actual_usage(actual_tokens, prompt.estimated_tokens)

                arc_text = self._extract_arc_summary_text(arc_result)
                if arc_text:
                    novel.arc_summary = self._trim_text_to_token_budget(
                        arc_text,
                        self._ARC_RESULT_MAX_TOKENS,
                    )
                    novel.arc_summary_chapter = completed_chapter
                    await session.commit()
                    logger.info(
                        "Generated arc summary for novel %d up to chapter %d",
                        novel_id, completed_chapter,
                    )
                else:
                    logger.warning(
                        "Arc summary response for novel %d up to chapter %d had no usable text",
                        novel_id, completed_chapter,
                    )
            except asyncio.TimeoutError:
                logger.warning("Arc summary generation timed out for novel %d", novel_id)
            except Exception:
                logger.exception("Arc summary generation failed for novel %d", novel_id)

    @staticmethod
    def _extract_arc_summary_text(result) -> str:
        """Extract arc summary text from JSON-mode or fallback responses."""
        if not result:
            return ""

        for value in (getattr(result, "body", ""), getattr(result, "summary", "")):
            text = (value or "").strip()
            if text:
                return text

        raw_text = (getattr(result, "raw_response", "") or "").strip()
        if not raw_text:
            return ""

        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            return raw_text

        if isinstance(parsed, dict):
            for key in ("body", "summary", "arc_summary", "text"):
                value = parsed.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            for value in parsed.values():
                if isinstance(value, str) and value.strip():
                    return value.strip()

        return ""

    @staticmethod
    def _trim_text_to_token_budget(text: str, token_budget: int) -> str:
        """Trim text to an approximate token budget while preserving prefix."""
        if not text or token_budget <= 0:
            return ""
        if estimate_tokens(text) <= token_budget:
            return text

        total_tokens = max(1, estimate_tokens(text))
        char_budget = max(200, int(len(text) * (token_budget / total_tokens)))
        trimmed = text[:char_budget]

        # Tighten until under budget.
        while trimmed and estimate_tokens(trimmed) > token_budget:
            char_budget = max(1, int(char_budget * 0.9))
            trimmed = text[:char_budget]

        return trimmed.strip()

    @staticmethod
    def _select_recent_summaries_within_budget(
        summaries: list[tuple[int, str]],
        token_budget: int,
    ) -> list[tuple[int, str]]:
        """Keep the newest chapter summaries that fit in token_budget."""
        if not summaries or token_budget <= 0:
            return []

        selected_rev: list[tuple[int, str]] = []
        used = 0
        for chapter_num, summary in reversed(summaries):
            text = (summary or "").strip()
            if not text:
                continue
            # Include light overhead for "Chapter N: " wrapper.
            need = estimate_tokens(text) + 12
            if selected_rev and used + need > token_budget:
                break
            if not selected_rev and need > token_budget:
                # Keep at least the latest summary (trimmed) if budget is tiny.
                text = TranslationPipeline._trim_text_to_token_budget(text, max(100, token_budget - 12))
                selected_rev.append((chapter_num, text))
                break
            selected_rev.append((chapter_num, text))
            used += need

        return list(reversed(selected_rev))

    async def _get_arc_summary(self, novel_id: int) -> str:
        """Get the latest available arc summary for a novel."""
        async with self.session_factory() as session:
            row = await session.execute(
                select(ArcSummary.summary)
                .where(
                    ArcSummary.novel_id == novel_id,
                    ArcSummary.summary != "",
                )
                .order_by(ArcSummary.up_to_chapter.desc())
                .limit(1)
            )
            latest_snapshot = row.scalar_one_or_none()
            if latest_snapshot:
                return self._trim_text_to_token_budget(
                    latest_snapshot,
                    self._ARC_PREV_SUMMARY_MAX_TOKENS,
                )

            novel = await session.get(Novel, novel_id)
            if not novel:
                return ""
            return self._trim_text_to_token_budget(
                novel.arc_summary or "",
                self._ARC_PREV_SUMMARY_MAX_TOKENS,
            )

    def _safe_legacy_arc_context_for_chapter(
        self,
        novel: Novel | None,
        chapter_number: int,
    ) -> tuple[str, int]:
        """Return legacy arc context as (summary, boundary) when it is safe."""
        if not novel or chapter_number <= 0:
            return ("", 0)

        interval = max(1, self.config.translation.arc_summary_interval)
        arc_boundary = int(novel.arc_summary_chapter or 0)
        if chapter_number < interval or arc_boundary < interval or arc_boundary > chapter_number:
            return ("", 0)

        summary = self._trim_text_to_token_budget(
            novel.arc_summary or "",
            self._ARC_PREV_SUMMARY_MAX_TOKENS,
        )
        if not summary:
            return ("", 0)
        return (summary, arc_boundary)

    def _format_arc_coverage_for_prompt(self, boundary_chapter: int, chapter_number: int) -> str:
        """Human-readable coverage label for arc context in translation prompts."""
        if boundary_chapter <= 0:
            return ""
        interval = max(1, self.config.translation.arc_summary_interval)
        focus_start = max(1, boundary_chapter - interval)
        return (
            f"Arc focus window: Chapters {focus_start}-{boundary_chapter}; current translation chapter is "
            f"{chapter_number} (do not assume events after Chapter {boundary_chapter})."
        )

    async def _get_arc_summary_for_chapter_with_boundary(
        self,
        novel_id: int,
        chapter_number: int,
    ) -> tuple[str, int]:
        """Resolve arc context as (summary, boundary_chapter) for one chapter."""
        if chapter_number <= 0:
            return ("", 0)

        interval = max(1, self.config.translation.arc_summary_interval)
        if chapter_number < interval:
            return ("", 0)

        async with self.session_factory() as session:
            past_or_equal_row = await session.execute(
                select(ArcSummary.up_to_chapter, ArcSummary.summary)
                .where(
                    ArcSummary.novel_id == novel_id,
                    ArcSummary.up_to_chapter <= chapter_number,
                    ArcSummary.summary != "",
                )
                .order_by(ArcSummary.up_to_chapter.desc())
                .limit(1)
            )
            row = past_or_equal_row.first()
            if row:
                boundary = int(row[0] or 0)
                summary = self._trim_text_to_token_budget(
                    row[1] or "",
                    self._ARC_PREV_SUMMARY_MAX_TOKENS,
                )
                if summary:
                    return (summary, boundary)

            novel = await session.get(Novel, novel_id)
            return self._safe_legacy_arc_context_for_chapter(novel, chapter_number)

    async def _get_arc_summary_for_chapter(self, novel_id: int, chapter_number: int) -> str:
        """Get arc context for one chapter from pre-generated arc snapshots.

        Uses the latest snapshot whose boundary is <= chapter_number and never
        injects arc context before the first interval boundary.
        """
        summary, _boundary = await self._get_arc_summary_for_chapter_with_boundary(novel_id, chapter_number)
        return summary

    async def _get_last_summary(self, novel_id: int) -> str:
        """Get the summary from the highest-numbered chapter that has one."""
        async with self.session_factory() as session:
            result = await session.execute(
                select(Chapter.summary)
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.summary != "",
                )
                .order_by(Chapter.chapter_number.desc())
                .limit(1)
            )
            row = result.scalar_one_or_none()
            return row or ""

    async def _get_last_summary_before_chapter(self, novel_id: int, before_chapter: int) -> str:
        """Get the latest available chapter summary strictly before a chapter number."""
        if before_chapter <= 1:
            return ""
        async with self.session_factory() as session:
            result = await session.execute(
                select(Chapter.summary)
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.chapter_number < before_chapter,
                    Chapter.summary != "",
                )
                .order_by(Chapter.chapter_number.desc())
                .limit(1)
            )
            row = result.scalar_one_or_none()
            return row or ""

    @staticmethod
    def _split_into_contiguous_groups(chapters: list[Chapter]) -> list[list[Chapter]]:
        """DEPRECATED: legacy orphan-grouping helper retained for compatibility.

        Active translation no longer groups orphans.
        """
        if not chapters:
            return []
        groups: list[list[Chapter]] = [[chapters[0]]]
        for prev, cur in zip(chapters, chapters[1:]):
            if cur.chapter_number != prev.chapter_number + 1:
                groups.append([cur])
            else:
                groups[-1].append(cur)
        return groups

    _BRIDGE_CHAPTER_COUNT = 3
    _BRIDGE_PER_CHAPTER_TOKENS = 2000
    _BRIDGE_MAX_OUTPUT_TOKENS = 500

    async def _generate_bridge_summaries(
        self,
        novel_id: int,
        groups: list[list[Chapter]],
        llm: AbstractLLM,
        rate_limiter: DualRateLimiter,
    ) -> dict[int, str]:
        """DEPRECATED: generate bridge summaries for orphan groups.

        Kept for legacy/manual flows; not used in active translate_novel path.
        """
        concurrency = self.config.translation.concurrency
        semaphore = asyncio.Semaphore(concurrency)
        results: dict[int, str] = {}

        async def _generate_one(g_idx: int, group: list[Chapter]) -> None:
            first_chapter_num = group[0].chapter_number
            async with self.session_factory() as session:
                result = await session.execute(
                    select(Chapter.chapter_number, Chapter.translated_content, Chapter.summary)
                    .where(
                        Chapter.novel_id == novel_id,
                        Chapter.status == ChapterStatus.TRANSLATED,
                        Chapter.chapter_number < first_chapter_num,
                    )
                    .order_by(Chapter.chapter_number.desc())
                    .limit(self._BRIDGE_CHAPTER_COUNT)
                )
                rows = list(result.all())

            if not rows:
                logger.debug("No preceding translated chapters for group %d (ch %d)", g_idx, first_chapter_num)
                return

            # Rows are DESC; reverse to chronological order
            rows.reverse()

            chapter_contents: list[tuple[int, str]] = []
            for ch_num, translated_content, summary in rows:
                content = (translated_content or "").strip()
                if not content:
                    content = (summary or "").strip()
                if not content:
                    continue
                trimmed = self._trim_text_to_token_budget(content, self._BRIDGE_PER_CHAPTER_TOKENS)
                chapter_contents.append((ch_num, trimmed))

            if not chapter_contents:
                return

            prompt = build_bridge_summary_prompt(
                chapter_contents=chapter_contents,
                target_chapter=first_chapter_num,
            )

            async with semaphore:
                try:
                    await rate_limiter.acquire(prompt.estimated_tokens)
                    bridge_result = await asyncio.wait_for(
                        llm.translate(
                            prompt.messages,
                            temperature=0.3,
                            max_tokens=self._BRIDGE_MAX_OUTPUT_TOKENS,
                        ),
                        timeout=self.config.translation.cleanup_timeout_seconds,
                    )
                    if bridge_result and bridge_result.rate_limit_headers:
                        rate_limiter.update_from_headers(bridge_result.rate_limit_headers)
                    if bridge_result:
                        actual_tokens = bridge_result.tokens_input + bridge_result.tokens_output
                        rate_limiter.report_actual_usage(actual_tokens, prompt.estimated_tokens)

                    text = self._extract_arc_summary_text(bridge_result)
                    if text:
                        results[g_idx] = text
                        logger.info(
                            "Bridge summary for group %d (ch %d): %d chars",
                            g_idx, first_chapter_num, len(text),
                        )
                    else:
                        logger.warning("Bridge summary for group %d returned no text", g_idx)
                except (asyncio.TimeoutError, Exception) as exc:
                    logger.warning(
                        "Bridge summary failed for group %d (ch %d): %s; "
                        "falling back to concatenated summaries",
                        g_idx, first_chapter_num, exc,
                    )
                    # Fallback: concatenate existing summaries
                    fallback_parts = []
                    for ch_num, translated_content, summary in rows:
                        s = (summary or "").strip()
                        if s:
                            fallback_parts.append(s)
                    if fallback_parts:
                        results[g_idx] = "\n\n".join(fallback_parts)

        tasks = [_generate_one(g_idx, group) for g_idx, group in enumerate(groups)]
        await asyncio.gather(*tasks, return_exceptions=True)

        logger.info(
            "Generated %d/%d bridge summaries for orphan groups",
            len(results), len(groups),
        )
        return results

    async def pre_summarize(self, novel_id: int, max_chapters: int | None = None) -> int:
        """Public entry point for pre-summarization (CLI/GUI).

        Args:
            novel_id: Novel to summarize.
            max_chapters: Limit to first N unsummarized chapters (None = all).

        Returns:
            Number of chapters that received summaries.
        """
        await self._pre_summarize_chapters(novel_id, max_chapters=max_chapters)

        # Count how many now have summaries
        async with self.session_factory() as session:
            result = await session.execute(
                select(func.count())
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.summary != "",
                    Chapter.summary.isnot(None),
                )
            )
            return result.scalar() or 0

    async def repair_cjk_summaries(self, novel_id: int) -> tuple[int, int]:
        """Find summaries with stray CJK and refine them via LLM.

        Sends each contaminated summary to the context_provider with a short
        repair prompt. Returns (found, repaired) counts.
        """
        _cjk_re = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

        async with self.session_factory() as session:
            result = await session.execute(
                select(Chapter)
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.summary.isnot(None),
                    Chapter.summary != "",
                )
                .order_by(Chapter.chapter_number)
            )
            all_chapters = list(result.scalars().all())

        dirty = [(ch.id, ch.chapter_number, ch.summary) for ch in all_chapters if _cjk_re.search(ch.summary or "")]

        if not dirty:
            logger.info("repair_cjk_summaries: no CJK contamination found")
            return 0, 0

        found = len(dirty)
        logger.info("repair_cjk_summaries: %d contaminated summaries", found)

        # Use stage1_tiers (step-flash → kimi-k2 cascade) — same as regular summarize
        available = set(self.config.api.keys())
        tiered_providers: list[list[tuple[str, AbstractLLM, DualRateLimiter]]] = []
        for tier in self.config.glossary.stage1_tiers:
            tier_group: list[tuple[str, AbstractLLM, DualRateLimiter]] = []
            for name in tier:
                if name in available and self.circuit_breaker.is_available(name):
                    try:
                        tier_group.append((name, self._create_llm(name), self._create_rate_limiter(name)))
                    except Exception:
                        pass
            if tier_group:
                tiered_providers.append(tier_group)

        if not tiered_providers:
            logger.error("repair_cjk_summaries: no usable providers")
            return found, 0

        semaphore = asyncio.Semaphore(self.config.translation.summary_concurrency)
        repaired = 0
        repaired_lock = asyncio.Lock()

        async def _repair_one(ch_id: int, ch_num: int, dirty_text: str, provider_idx: int) -> None:
            nonlocal repaired
            async with semaphore:
                prompt = build_summary_cjk_repair_prompt(dirty_text)
                for tier_group in tiered_providers:
                    pname, llm, rl = tier_group[provider_idx % len(tier_group)]
                    try:
                        await rl.acquire(prompt.estimated_tokens)
                        result = await asyncio.wait_for(
                            llm.translate(
                                prompt.messages,
                                json_mode=False,
                                max_tokens=self.config.translation.summary_max_tokens,
                                temperature=0.1,
                            ),
                            timeout=60.0,
                        )
                        if result and result.rate_limit_headers:
                            rl.update_from_headers(result.rate_limit_headers)
                        clean = (
                            getattr(result, "body", "") or
                            getattr(result, "raw_response", "") or ""
                        ).strip()
                        if clean and not _cjk_re.search(clean):
                            async with self.session_factory() as session:
                                ch = await session.get(Chapter, ch_id)
                                if ch:
                                    ch.summary = clean
                                    await session.commit()
                            async with repaired_lock:
                                repaired += 1
                            logger.debug("repair_cjk_summaries: ch%d fixed (provider=%s)", ch_num, pname)
                            return
                        else:
                            logger.warning("repair_cjk_summaries: ch%d still dirty after repair (provider=%s)", ch_num, pname)
                    except Exception:
                        logger.warning("repair_cjk_summaries: ch%d failed (provider=%s)", ch_num, pname, exc_info=True)
                        self.circuit_breaker.trip(pname)

        tasks = [asyncio.create_task(_repair_one(ch_id, ch_num, text, idx)) for idx, (ch_id, ch_num, text) in enumerate(dirty)]
        await asyncio.gather(*tasks, return_exceptions=True)

        logger.info("repair_cjk_summaries: repaired %d/%d", repaired, found)
        return found, repaired

    async def pre_generate_arc_summaries(self, novel_id: int) -> int:
        """Public entry point for arc summary pre-generation (CLI/GUI).

        Returns:
            Number of persisted arc summary snapshot rows for this novel.
        """
        await self._pre_generate_arc_summaries(novel_id)

        async with self.session_factory() as session:
            result = await session.execute(
                select(func.count())
                .select_from(ArcSummary)
                .where(
                    ArcSummary.novel_id == novel_id,
                    ArcSummary.summary != "",
                )
            )
            return result.scalar() or 0

    async def _pre_summarize_chapters(self, novel_id: int, max_chapters: int | None = None) -> None:
        """Generate English summaries from Chinese source for all unsummarized chapters.

        Uses NIM free-tier models (round-robin via stage1_tiers) to generate
        factual English chapter summaries directly from Chinese source text.
        Idempotent: skips chapters that already have a summary.
        """
        async with self.session_factory() as session:
            query = (
                select(Chapter)
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.status.in_([ChapterStatus.SCRAPED, ChapterStatus.ERROR]),
                    Chapter.raw_content != "",
                    (Chapter.summary == "") | (Chapter.summary.is_(None)),
                )
                .order_by(Chapter.chapter_number)
            )
            if max_chapters:
                query = query.limit(max_chapters)
            result = await session.execute(query)
            chapters = list(result.scalars().all())

        if not chapters:
            logger.info("Pre-summarize: all chapters already have summaries")
            return

        # Load glossary for filtering
        async with self.session_factory() as session:
            gloss_result = await session.execute(
                select(GlossaryEntry.source_term, GlossaryEntry.target_term)
                .where(GlossaryEntry.novel_id == novel_id)
            )
            all_glossary = list(gloss_result.all())

        # Build tiered provider list — use summary_tiers if configured, else stage1_tiers.
        s1_tiers = self.config.glossary.summary_tiers or self.config.glossary.stage1_tiers
        available = set(self.config.api.keys())

        # Resolve tiers: list[list[tuple[name, llm, rl]]]
        tiered_providers: list[list[tuple[str, AbstractLLM, DualRateLimiter]]] = []
        for tier in s1_tiers:
            tier_group: list[tuple[str, AbstractLLM, DualRateLimiter]] = []
            for name in tier:
                if name in available and self.circuit_breaker.is_available(name):
                    try:
                        llm = self._create_llm(name)
                        rl = self._create_rate_limiter(name)
                        tier_group.append((name, llm, rl))
                    except Exception:
                        logger.warning("Pre-summarize: failed to create LLM for %s", name)
            if tier_group:
                tiered_providers.append(tier_group)

        # Fallback tier: context_provider (paid)
        ctx_provider = self._resolve_provider(
            self.config.translation.routing.context_provider,
        )
        try:
            ctx_llm = self._create_llm(ctx_provider)
            ctx_rl = self._create_rate_limiter(ctx_provider)
            tiered_providers.append([(ctx_provider, ctx_llm, ctx_rl)])
        except Exception:
            logger.warning("Pre-summarize: failed to create fallback LLM %s", ctx_provider)

        if not tiered_providers:
            logger.error("Pre-summarize: no usable providers")
            return

        total = len(chapters)
        completed = 0
        progress_lock = asyncio.Lock()
        summary_max_tokens = self.config.translation.summary_max_tokens

        nim_count = sum(len(t) for t in tiered_providers[:-1])  # all tiers except fallback
        logger.info(
            "Pre-summarize: %d chapters, %d providers, RPM-gated",
            total, nim_count,
        )

        RETRY_BACKOFF = [10.0, 30.0, 60.0]

        async def _summarize_one(chapter: Chapter, provider_idx: int) -> None:
            nonlocal completed
            if self._shutdown.is_set():
                return

            # Filter glossary: only entries whose source_term appears in chapter text
            raw = chapter.raw_content or ""
            pairs = [
                (src, tgt) for src, tgt in all_glossary
                if src in raw
            ]

            prompt = build_chapter_summary_prompt(
                chapter_text=raw,
                chapter_number=chapter.chapter_number,
                glossary_pairs=pairs if pairs else None,
            )

            # Fire and retry with backoff — retries sleep independently so other
            # in-flight chapters keep consuming RPM slots unblocked.
            pname, llm, rl = tiered_providers[0][provider_idx % len(tiered_providers[0])]
            for attempt in range(len(RETRY_BACKOFF) + 1):
                if self._shutdown.is_set():
                    return
                try:
                    await rl.acquire(prompt.estimated_tokens)
                    result = await asyncio.wait_for(
                        llm.translate(
                            prompt.messages,
                            json_mode=False,
                            max_tokens=summary_max_tokens,
                            temperature=0.3,
                        ),
                        timeout=self.config.translation.summary_timeout_seconds,
                    )
                    if result and result.rate_limit_headers:
                        rl.update_from_headers(result.rate_limit_headers)
                    if result:
                        rl.report_actual_usage(
                            result.tokens_input + result.tokens_output,
                            prompt.estimated_tokens,
                        )

                    summary_text = (
                        getattr(result, "body", "") or
                        getattr(result, "raw_response", "") or ""
                    ).strip()

                    if summary_text:
                        async with self.session_factory() as session:
                            ch = await session.get(Chapter, chapter.id)
                            if ch and not (ch.summary or "").strip():
                                ch.summary = summary_text
                                await session.commit()
                        logger.debug(
                            "Pre-summarize: chapter %d done (%d chars)",
                            chapter.chapter_number, len(summary_text),
                        )
                        break  # success
                    else:
                        logger.warning(
                            "Pre-summarize: empty response for chapter %d", chapter.chapter_number,
                        )
                        break
                except Exception as e:
                    if attempt < len(RETRY_BACKOFF):
                        wait = RETRY_BACKOFF[attempt]
                        logger.warning(
                            "Pre-summarize: chapter %d failed (attempt %d): %s — retrying in %.0fs",
                            chapter.chapter_number, attempt + 1, e, wait,
                        )
                        await asyncio.sleep(wait)
                    else:
                        logger.error(
                            "Pre-summarize: chapter %d failed after %d retries: %s",
                            chapter.chapter_number, len(RETRY_BACKOFF), e,
                        )

            async with progress_lock:
                    completed += 1
                    await bus.emit(
                        SUMMARY_PROGRESS,
                        novel_id=novel_id,
                        completed=completed,
                        total=total,
                        pct=completed / total,
                    )

        tasks = [
            asyncio.create_task(_summarize_one(ch, idx))
            for idx, ch in enumerate(chapters)
        ]
        await asyncio.gather(*tasks, return_exceptions=True)

        logger.info("Pre-summarize: completed %d/%d chapters", completed, total)

    async def _pre_generate_arc_summaries(
        self,
        novel_id: int,
    ) -> None:
        """Pre-generate arc summaries at each interval boundary.

        Called after _pre_summarize_chapters to ensure all chapter summaries
        exist.  Uses NIM tiered cascade (same as chapter summaries) with
        context_provider as last-resort fallback.
        """
        interval = self.config.translation.arc_summary_interval
        if interval <= 0:
            return

        async with self.session_factory() as session:
            novel = await session.get(Novel, novel_id)
            if not novel:
                return

            # Find all chapters with summaries (any status — not just TRANSLATED)
            result = await session.execute(
                select(Chapter.chapter_number, Chapter.summary)
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.summary != "",
                    Chapter.summary.isnot(None),
                )
                .order_by(Chapter.chapter_number)
            )
            all_summaries = {row[0]: row[1] for row in result.all()}

            arc_result = await session.execute(
                select(ArcSummary.up_to_chapter, ArcSummary.summary)
                .where(ArcSummary.novel_id == novel_id)
                .order_by(ArcSummary.up_to_chapter.asc())
            )
            existing_snapshots = {
                row[0]: (row[1] or "").strip()
                for row in arc_result.all()
                if (row[1] or "").strip()
            }
            if (novel.arc_summary or "").strip() and (novel.arc_summary_chapter or 0) > 0:
                existing_snapshots.setdefault(
                    novel.arc_summary_chapter,
                    (novel.arc_summary or "").strip(),
                )

        if not all_summaries:
            return

        max_chapter = max(all_summaries)
        boundaries = list(range(interval, max_chapter + 1, interval))

        if not boundaries:
            logger.debug("Pre-generate arcs: no new boundaries needed")
            return

        pending_boundaries = [b for b in boundaries if not existing_snapshots.get(b)]
        if not pending_boundaries:
            latest_boundary = max(boundaries)
            latest_summary = existing_snapshots.get(latest_boundary, "")
            if latest_summary:
                async with self.session_factory() as session:
                    novel = await session.get(Novel, novel_id)
                    if novel and latest_boundary >= (novel.arc_summary_chapter or 0):
                        novel.arc_summary = latest_summary
                        novel.arc_summary_chapter = latest_boundary
                        await session.commit()
            logger.info(
                "Pre-generate arc summaries: all %d boundaries already available",
                len(boundaries),
            )
            return

        # ── Build tiered NIM cascade (same pattern as _pre_summarize_chapters) ──
        s1_tiers = self.config.glossary.summary_tiers or self.config.glossary.stage1_tiers
        available = set(self.config.api.keys())

        tiered_providers: list[list[tuple[str, AbstractLLM, DualRateLimiter]]] = []
        for tier in s1_tiers:
            tier_group: list[tuple[str, AbstractLLM, DualRateLimiter]] = []
            for name in tier:
                if name in available and self.circuit_breaker.is_available(name):
                    try:
                        llm = self._create_llm(name)
                        rl = self._create_rate_limiter(name)
                        tier_group.append((name, llm, rl))
                    except Exception:
                        logger.warning("Pre-generate arcs: failed to create LLM for %s", name)
            if tier_group:
                tiered_providers.append(tier_group)

        # Fallback tier: context_provider (paid)
        ctx_provider = self._resolve_provider(
            self.config.translation.routing.context_provider,
        )
        try:
            ctx_llm = self._create_llm(ctx_provider)
            ctx_rl = self._create_rate_limiter(ctx_provider)
            tiered_providers.append([(ctx_provider, ctx_llm, ctx_rl)])
        except Exception:
            logger.warning("Pre-generate arcs: failed to create fallback LLM %s", ctx_provider)

        if not tiered_providers:
            logger.error("Pre-generate arcs: no usable providers")
            return

        nim_count = sum(len(t) for t in tiered_providers[:-1])
        logger.info(
            "Pre-generate arc summaries: %d total boundaries (%d pending), %d NIM providers + fallback",
            len(boundaries), len(pending_boundaries), nim_count,
        )

        for i, up_to in enumerate(boundaries):
            if self._shutdown.is_set():
                break

            if existing_snapshots.get(up_to):
                await bus.emit(
                    ARC_SUMMARY_PROGRESS,
                    novel_id=novel_id,
                    completed=i + 1,
                    total=len(boundaries),
                )
                continue

            # Gather chapter summaries for this interval
            prev_boundary = up_to - interval
            summaries = [
                (ch_num, all_summaries[ch_num])
                for ch_num in sorted(all_summaries)
                if prev_boundary < ch_num <= up_to
            ]
            if not summaries:
                await bus.emit(
                    ARC_SUMMARY_PROGRESS,
                    novel_id=novel_id,
                    completed=i + 1,
                    total=len(boundaries),
                )
                continue

            previous_arc = self._trim_text_to_token_budget(
                existing_snapshots.get(prev_boundary, ""),
                self._ARC_PREV_SUMMARY_MAX_TOKENS,
            )

            # Budget-trim summaries
            arc_prompt_budget = min(
                self._ARC_PROMPT_MAX_TOKENS,
                max(4_000, self.config.translation.max_context_tokens - 2_000),
            )
            summary_budget = min(
                self._ARC_CHAPTER_SUMMARIES_MAX_TOKENS,
                max(2_000, arc_prompt_budget - estimate_tokens(previous_arc) - 800),
            )
            summaries = self._select_recent_summaries_within_budget(summaries, summary_budget)
            if not summaries:
                continue

            prompt = build_arc_summary_prompt(
                chapter_summaries=summaries,
                previous_arc_summary=previous_arc,
                up_to_chapter=up_to,
            )

            # Defensive trim
            while prompt.estimated_tokens > arc_prompt_budget and len(summaries) > 1:
                summaries = summaries[1:]
                prompt = build_arc_summary_prompt(
                    chapter_summaries=summaries,
                    previous_arc_summary=previous_arc,
                    up_to_chapter=up_to,
                )

            # Tiered cascade: try each tier in order, round-robin within tier
            arc_text = ""
            for tier_group in tiered_providers:
                if self._shutdown.is_set():
                    break
                pname, llm, rl = tier_group[i % len(tier_group)]
                try:
                    await rl.acquire(prompt.estimated_tokens)
                    arc_result = await asyncio.wait_for(
                        llm.translate(
                            prompt.messages,
                            temperature=0.3,
                            max_tokens=min(
                                self.config.translation.max_output_tokens,
                                self._ARC_GENERATION_MAX_OUTPUT_TOKENS,
                            ),
                        ),
                        timeout=self.config.translation.summary_timeout_seconds,
                    )
                    if arc_result and arc_result.rate_limit_headers:
                        rl.update_from_headers(arc_result.rate_limit_headers)
                    if arc_result:
                        actual_tokens = arc_result.tokens_input + arc_result.tokens_output
                        rl.report_actual_usage(actual_tokens, prompt.estimated_tokens)

                    arc_text = self._extract_arc_summary_text(arc_result)
                    if arc_text:
                        break  # success — don't try next tier
                    logger.warning(
                        "Pre-generate arcs: empty response for boundary %d (provider=%s)",
                        up_to, pname,
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        "Pre-generate arcs: timeout for boundary %d (provider=%s)",
                        up_to, pname,
                    )
                    self.circuit_breaker.trip(pname)
                except Exception:
                    logger.warning(
                        "Pre-generate arcs: failed boundary %d (provider=%s)",
                        up_to, pname, exc_info=True,
                    )
                    self.circuit_breaker.trip(pname)

            if arc_text:
                arc_text = self._trim_text_to_token_budget(
                    arc_text, self._ARC_RESULT_MAX_TOKENS,
                )
                async with self.session_factory() as session:
                    snapshot = await session.scalar(
                        select(ArcSummary).where(
                            ArcSummary.novel_id == novel_id,
                            ArcSummary.up_to_chapter == up_to,
                        )
                    )
                    if snapshot:
                        snapshot.summary = arc_text
                    else:
                        session.add(
                            ArcSummary(
                                novel_id=novel_id,
                                up_to_chapter=up_to,
                                summary=arc_text,
                            )
                        )

                    novel = await session.get(Novel, novel_id)
                    if novel:
                        if up_to >= (novel.arc_summary_chapter or 0):
                            novel.arc_summary = arc_text
                            novel.arc_summary_chapter = up_to
                        await session.commit()
                existing_snapshots[up_to] = arc_text
                logger.info(
                    "Generated arc summary for novel %d up to chapter %d",
                    novel_id, up_to,
                )

            await bus.emit(
                ARC_SUMMARY_PROGRESS,
                novel_id=novel_id,
                completed=i + 1,
                total=len(boundaries),
            )

        latest_ready = max((b for b in boundaries if existing_snapshots.get(b)), default=0)
        if latest_ready > 0:
            latest_summary = existing_snapshots[latest_ready]
            async with self.session_factory() as session:
                novel = await session.get(Novel, novel_id)
                if novel and latest_ready >= (novel.arc_summary_chapter or 0):
                    novel.arc_summary = latest_summary
                    novel.arc_summary_chapter = latest_ready
                    await session.commit()

        logger.info("Pre-generate arc summaries: done")

    def request_shutdown(self):
        """Signal the pipeline to stop after the current chapter."""
        self._shutdown.set()

    def reset_shutdown(self):
        """Clear the shutdown signal for restarting."""
        self._shutdown.clear()
