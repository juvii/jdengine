"""JDEngine — Webnovel Translation Engine CLI.

Usage:
    python main.py import <source> [--title NAME] [--site auto|local|sonovel]
    python main.py extract <novel_id> [--chapters N]
    python main.py translate <novel_id>
    python main.py export <novel_id> [--output DIR] [--range START-END]
    python main.py status [novel_id]
    python main.py glossary <novel_id> [--format table|json]
    python main.py mature <novel_id> [--min-chapters N] [--dry-run]
    python main.py audit <novel_id> [--report-limit N]
    python main.py normalize-titles <novel_id> [--mode source|chapter]
    python main.py source-sync <novel_id> --base-source novel.txt --better-source better.txt
    python main.py enrich <novel_id> [--force] [--skip-translate] [--skip-cover]
    python main.py postprocess scan <novel_id>
    python main.py postprocess prepare <novel_id>
    python main.py gui

Full pipeline:
    python main.py run <source> [--title NAME] [--site auto|local|sonovel]
"""

import argparse
import asyncio
import json
import logging
import logging.handlers
from pathlib import Path

from sqlalchemy import func

from src.core.database import close_db, init_db

# Console handler: INFO level, short time format
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

# File handler: DEBUG level, full datetime, rotating 10MB x 3 backups
_log_dir = Path("data")
_log_dir.mkdir(parents=True, exist_ok=True)
_file_handler = logging.handlers.RotatingFileHandler(
    _log_dir / "jdengine.log",
    maxBytes=10 * 1024 * 1024,  # 10 MB
    backupCount=3,
    encoding="utf-8",
)
_file_handler.setLevel(logging.DEBUG)
_file_handler.setFormatter(
    logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
)
logging.getLogger().addHandler(_file_handler)

logger = logging.getLogger("jdengine")


async def cmd_import(args, session_factory):
    """Import a novel from local files."""
    from src.modules.ingest.importer import import_novel

    novel_id = await import_novel(
        source=args.source,
        session_factory=session_factory,
        novel_title=args.title,
        site=args.site,
        so_novel_cmd=args.so_novel_cmd,
        so_novel_home=args.so_novel_home,
        so_novel_timeout_seconds=args.so_novel_timeout,
    )
    print(f"Imported novel (id={novel_id})")
    return novel_id


async def cmd_extract(args, session_factory):
    """Run glossary seed extraction."""
    from sqlalchemy import select, update

    from src.core.config import get_config
    from src.core.models import Chapter, Novel
    from src.engine.pipeline import TranslationPipeline

    config = get_config()

    # Apply genre profile override from CLI
    if getattr(args, "genre_profile", None):
        async with session_factory() as session:
            novel = await session.get(Novel, args.novel_id)
            if novel and novel.genre_profile != args.genre_profile:
                novel.genre_profile = args.genre_profile
                await session.commit()
                print(f"Set genre profile to: {args.genre_profile}")

    # Reset previously failed chapters so they get re-extracted
    if args.retry_failed:
        async with session_factory() as session:
            result = await session.execute(
                select(Chapter.id, Chapter.chapter_number, Chapter.extraction_error)
                .where(
                    Chapter.novel_id == args.novel_id,
                    Chapter.extraction_error != "",
                )
            )
            failed_rows = list(result.all())
            if failed_rows:
                failed_ids = [row[0] for row in failed_rows]
                await session.execute(
                    update(Chapter)
                    .where(Chapter.id.in_(failed_ids))
                    .values(glossary_extracted=False, extraction_error="")
                )
                await session.commit()
                print(f"Reset {len(failed_rows)} previously failed chapter(s) for retry:")
                for _ch_id, ch_num, error in failed_rows[:10]:
                    print(f"  chapter {ch_num}: {error}")
                if len(failed_rows) > 10:
                    print(f"  ... and {len(failed_rows) - 10} more")
            else:
                print("No previously failed chapters to retry")

    pipeline = TranslationPipeline(config, session_factory)

    mode = getattr(args, "mode", None)

    if args.stage1_only:
        new_count = await pipeline.extract_stage1(
            novel_id=args.novel_id,
            max_chapters=args.chapters,
            mode_override=mode,
        )
        print(f"Stage-1 scan complete: {new_count} raw terms persisted")

        # Show raw term count
        from src.core.models import RawExtractionTerm

        async with session_factory() as session:
            from sqlalchemy import func as sqlfunc

            total = (await session.execute(
                select(sqlfunc.count()).select_from(RawExtractionTerm)
                .where(RawExtractionTerm.novel_id == args.novel_id)
            )).scalar() or 0
            print(f"Total raw terms for novel {args.novel_id}: {total}")
        return []

    if args.stage2_only:
        refined = await pipeline.extract_stage2(novel_id=args.novel_id, max_terms=getattr(args, "max_terms", None))
        print(f"Stage-2 refinement complete: {len(refined)} glossary terms")
        for t in refined[:30]:
            print(f"  {t.get('source', '?')} → {t.get('suggested', '?')} [{t.get('category', '?')}]")
        if len(refined) > 30:
            print(f"  ... and {len(refined) - 30} more")
        return refined

    terms = await pipeline.extract_glossary(
        novel_id=args.novel_id,
        max_chapters=args.chapters,
        mode_override=mode,
    )
    print(f"Extracted {len(terms)} glossary terms:")
    for t in terms[:30]:
        print(f"  {t.get('source', '?')} → {t.get('suggested', '?')} [{t.get('category', '?')}]")
    if len(terms) > 30:
        print(f"  ... and {len(terms) - 30} more")

    # Print extraction error summary
    async with session_factory() as session:
        err_result = await session.execute(
            select(Chapter.chapter_number, Chapter.extraction_error)
            .where(
                Chapter.novel_id == args.novel_id,
                Chapter.extraction_error != "",
            )
            .order_by(Chapter.chapter_number)
        )
        error_rows = list(err_result.all())
        if error_rows:
            print(f"\n{len(error_rows)} chapter(s) had extraction errors:")
            for ch_num, error in error_rows[:20]:
                print(f"  chapter {ch_num}: {error}")
            if len(error_rows) > 20:
                print(f"  ... and {len(error_rows) - 20} more")
            print("Run with --retry-failed to retry these chapters")

    return terms


async def cmd_summarize(args, session_factory):
    """Pre-generate English chapter summaries from Chinese source text."""
    from src.core.config import get_config
    from src.core.events import SUMMARY_PROGRESS, bus
    from src.engine.pipeline import TranslationPipeline

    config = get_config()
    pipeline = TranslationPipeline(config, session_factory)

    if getattr(args, "repair_cjk", False):
        found, repaired = await pipeline.repair_cjk_summaries(novel_id=args.novel_id)
        print(f"Done. Found {found} dirty summaries, repaired {repaired}.")
        return

    def on_progress(**kwargs):
        print(
            f"\r  Summarizing: {kwargs['completed']}/{kwargs['total']} "
            f"({kwargs['pct']:.0%})",
            end="", flush=True,
        )

    bus.on(SUMMARY_PROGRESS, on_progress)
    try:
        total_with_summaries = await pipeline.pre_summarize(
            novel_id=args.novel_id,
            max_chapters=args.chapters,
        )
    finally:
        bus.off(SUMMARY_PROGRESS, on_progress)

    print(f"\nDone. {total_with_summaries} chapters now have summaries.")


async def cmd_arc_summary(args, session_factory):
    """Pre-generate arc summaries at each interval boundary."""
    from src.core.config import get_config
    from src.core.events import ARC_SUMMARY_PROGRESS, bus
    from src.engine.pipeline import TranslationPipeline

    config = get_config()
    pipeline = TranslationPipeline(config, session_factory)

    def on_progress(**kwargs):
        print(
            f"\r  Arc summaries: {kwargs.get('completed', '?')}/{kwargs.get('total', '?')} "
            f"({kwargs.get('pct', 0):.0%})",
            end="", flush=True,
        )

    bus.on(ARC_SUMMARY_PROGRESS, on_progress)
    try:
        total = await pipeline.pre_generate_arc_summaries(novel_id=args.novel_id)
    finally:
        bus.off(ARC_SUMMARY_PROGRESS, on_progress)

    print(f"\nDone. {total} arc summary snapshots available.")


async def cmd_translate(args, session_factory):
    """Translate all pending chapters."""
    from src.core.config import get_config
    from src.engine.pipeline import TranslationPipeline

    config = get_config()

    # Apply genre profile override from CLI
    if getattr(args, "genre_profile", None):
        from src.core.models import Novel
        async with session_factory() as session:
            novel = await session.get(Novel, args.novel_id)
            if novel and novel.genre_profile != args.genre_profile:
                novel.genre_profile = args.genre_profile
                await session.commit()
                print(f"Set genre profile to: {args.genre_profile}")

    pipeline = TranslationPipeline(config, session_factory)

    # Handle Ctrl+C gracefully
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(
        __import__("signal").SIGINT,
        lambda: (print("\nShutting down after current chapter..."), pipeline.request_shutdown()),
    )

    await pipeline.translate_novel(args.novel_id, chapter_limit=args.chapters)


async def _do_export(novel_id, session_factory, output_dir, fmt, chapter_range=None, include_glossary_map=False):
    """Dispatch export based on format choice."""
    paths = []

    if fmt in ("markdown", "both", "all"):
        from src.modules.ingest.export import export_novel

        path = await export_novel(
            novel_id=novel_id,
            session_factory=session_factory,
            output_dir=output_dir,
            chapter_range=chapter_range,
            include_glossary_map=include_glossary_map,
        )
        paths.append(("markdown", path))

    if fmt in ("epub", "both", "all"):
        from src.modules.ingest.epub_export import export_novel_epub

        path = await export_novel_epub(
            novel_id=novel_id,
            session_factory=session_factory,
            output_dir=output_dir,
            chapter_range=chapter_range,
        )
        paths.append(("epub", path))

    return paths


async def cmd_export(args, session_factory):
    """Export translated chapters."""
    chapter_range = None
    if args.range:
        parts = args.range.split("-")
        chapter_range = (int(parts[0]), int(parts[1]))

    fmt = getattr(args, "format", None) or "markdown"
    glossary_map = getattr(args, "glossary_map", False)
    paths = await _do_export(args.novel_id, session_factory, args.output, fmt, chapter_range, include_glossary_map=glossary_map)
    for label, path in paths:
        print(f"Exported {label} to {path}")


async def cmd_status(args, session_factory):
    """Show novel/chapter status with cache efficiency and cost metrics."""
    from sqlalchemy import func, select

    from src.core.models import Chapter, ChapterStatus, Novel

    async with session_factory() as session:
        if args.novel_id:
            novel = await session.get(Novel, args.novel_id)
            if not novel:
                print(f"Novel {args.novel_id} not found")
                return

            # Count chapters by status
            result = await session.execute(
                select(Chapter.status, func.count())
                .where(Chapter.novel_id == args.novel_id)
                .group_by(Chapter.status)
            )
            counts = {row[0].value: row[1] for row in result.all()}

            # Token totals
            token_result = await session.execute(
                select(
                    func.sum(Chapter.token_count_source),
                    func.sum(Chapter.token_count_target),
                )
                .where(
                    Chapter.novel_id == args.novel_id,
                    Chapter.status == ChapterStatus.TRANSLATED,
                )
            )
            token_row = token_result.one()
            tokens_in = token_row[0] or 0
            tokens_out = token_row[1] or 0

            # Cache metrics
            cache_result = await session.execute(
                select(
                    func.sum(Chapter.cache_hit_tokens),
                    func.sum(Chapter.cache_miss_tokens),
                )
                .where(
                    Chapter.novel_id == args.novel_id,
                    Chapter.status == ChapterStatus.TRANSLATED,
                )
            )
            cache_row = cache_result.one()
            cache_hit = cache_row[0] or 0
            cache_miss = cache_row[1] or 0
            cache_total = cache_hit + cache_miss
            cache_pct = (cache_hit / cache_total * 100) if cache_total > 0 else 0

            # Cost metrics
            cost_result = await session.execute(
                select(func.sum(Chapter.translation_cost_usd))
                .where(
                    Chapter.novel_id == args.novel_id,
                    Chapter.status == ChapterStatus.TRANSLATED,
                )
            )
            total_cost = cost_result.scalar() or 0.0

            # Duration
            duration_result = await session.execute(
                select(func.sum(Chapter.translation_duration_ms))
                .where(
                    Chapter.novel_id == args.novel_id,
                    Chapter.status == ChapterStatus.TRANSLATED,
                )
            )
            total_duration_ms = duration_result.scalar() or 0

            translated_count = counts.get("translated", 0) + counts.get("exported", 0)

            print(f"Novel: {novel.title} (id={novel.id})")
            if novel.original_title and novel.original_title != novel.title:
                print(f"Original title: {novel.original_title}")
            print(f"Status: {novel.status.value}")
            print(f"Total chapters: {novel.total_chapters}")
            if novel.genre_translated or novel.genre_original:
                print(f"Genre: {novel.genre_translated or novel.genre_original}")
            if novel.completion_status:
                print(f"Completion: {novel.completion_status}")
            if novel.word_count:
                print(f"Word count: {novel.word_count:,}")
            if novel.cover_local_path or novel.cover_url:
                print(f"Cover: {novel.cover_local_path or novel.cover_url}")
            if novel.synopsis_translated:
                # Truncate long synopses for display
                syn = novel.synopsis_translated
                if len(syn) > 300:
                    syn = syn[:300] + "..."
                print(f"Synopsis: {syn}")
            elif novel.synopsis_original:
                syn = novel.synopsis_original
                if len(syn) > 200:
                    syn = syn[:200] + "..."
                print(f"Synopsis (CN): {syn}")
            print()

            # Chapter breakdown
            print("Chapters:")
            for status, count in sorted(counts.items()):
                print(f"  {status}: {count}")
            print()

            # Token & performance stats
            print("Performance:")
            print(f"  Input tokens:  {tokens_in:,}")
            print(f"  Output tokens: {tokens_out:,}")
            if total_duration_ms > 0:
                duration_min = total_duration_ms / 60_000
                avg_ms = total_duration_ms / translated_count if translated_count else 0
                print(f"  Total time:{duration_min:.1f} min")
                print(f"Avg per ch:    {avg_ms:.0f} ms")
            print()

            # Cache efficiency
            if cache_total > 0:
                print("Cache Efficiency:")
                print(f"  Hit tokens:    {cache_hit:,}")
                print(f"  Miss tokens:   {cache_miss:,}")
                print(f"  Hit rate:      {cache_pct:.1f}%")
                savings = cache_hit * (0.28 - 0.028) / 1_000_000
                print(f"  Savings:       ${savings:.4f}")
                print()

            # Cost
            if total_cost > 0 or translated_count > 0:
                avg_cost = total_cost / translated_count if translated_count else 0
                remaining = sum(
                    c for s, c in counts.items()
                    if s in ("scraped", "pending", "error")
                )
                est_remaining = avg_cost * remaining if avg_cost > 0 else 0

                print("Cost:")
                print(f"  Total:${total_cost:.4f}")
                print(f"  Per chapter:   ${avg_cost:.6f}")
                if remaining > 0:
                    print(f"  Est remaining: ${est_remaining:.4f} ({remaining} chapters)")
                print()

        else:
            # List all novels
            result = await session.execute(select(Novel).order_by(Novel.id))
            novels = result.scalars().all()
            if not novels:
                print("No novels in database")
                return
            for novel in novels:
                # Quick cost lookup
                cost_result = await session.execute(
                    select(func.sum(Chapter.translation_cost_usd))
                    .where(Chapter.novel_id == novel.id)
                )
                cost = cost_result.scalar() or 0.0
                cost_str = f" ${cost:.4f}" if cost > 0 else ""
                print(
                    f"  [{novel.id}] {novel.title} — {novel.status.value} "
                    f"({novel.total_chapters} chapters){cost_str}"
                )


async def cmd_enrich(args, session_factory):
    """Fetch and translate novel metadata."""
    from src.modules.ingest.metadata import enrich_novel

    ok = await enrich_novel(
        args.novel_id,
        session_factory,
        force=args.force,
        skip_translate=args.skip_translate,
        skip_cover=args.skip_cover,
    )
    if ok:
        print(f"Enrichment complete for novel {args.novel_id}")
    else:
        print(f"Enrichment skipped for novel {args.novel_id} (not found, already enriched, or no results)")


async def cmd_glossary(args, session_factory):
    """Show glossary for a novel."""
    from sqlalchemy import select

    from src.core.models import GlossaryEntry

    async with session_factory() as session:
        result = await session.execute(
            select(GlossaryEntry)
            .where(GlossaryEntry.novel_id == args.novel_id)
            .order_by(GlossaryEntry.tier, GlossaryEntry.category, GlossaryEntry.source_term)
        )
        entries = result.scalars().all()
        if not entries:
            print("No glossary entries")
            return

    if args.format == "json":
        data = [
            {
                "source": e.source_term,
                "target": e.target_term,
                "category": e.category.value,
                "tier": e.tier,
                "pinyin": e.pinyin,
                "context": e.context_note,
                "locked": e.locked,
                "auto": e.auto_extracted,
                "ai_stage": e.extraction_stage,
                "ai_provider": e.extraction_provider,
                "ai_model": e.extraction_model,
            }
            for e in entries
        ]
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        current_tier = None
        for e in entries:
            if e.tier != current_tier:
                current_tier = e.tier
                tier_label = {1: "ALWAYS", 2: "KEYWORD", 3: "DIRECT"}.get(e.tier, "?")
                print(f"\n--- Tier {e.tier} ({tier_label}) ---")
            lock = "L" if e.locked else " "
            auto = "A" if e.auto_extracted else " "
            ai_bits = [bit for bit in [e.extraction_stage, e.extraction_provider, e.extraction_model] if bit]
            ai_suffix = f" [AI: {'/'.join(ai_bits)}]" if ai_bits else ""
            print(f"[{lock}{auto}] {e.source_term} → {e.target_term} ({e.category.value}){ai_suffix}")


async def cmd_glossary_refine(args, session_factory):
    """Quality-review glossary entries using corpus-sampled context."""
    from src.core.config import get_config
    from src.core.models import Novel
    from src.engine.pipeline import TranslationPipeline

    config = get_config()

    # Apply genre profile override from CLI
    if getattr(args, "genre_profile", None):
        async with session_factory() as session:
            novel = await session.get(Novel, args.novel_id)
            if novel and novel.genre_profile != args.genre_profile:
                novel.genre_profile = args.genre_profile
                await session.commit()
                print(f"Set genre profile to: {args.genre_profile}")

    pipeline = TranslationPipeline(config, session_factory)

    min_freq = args.min_freq or config.glossary.refine_frequency_threshold
    batch_size = args.batch_size or config.glossary.refine_batch_size

    result = await pipeline.refine_glossary(
        novel_id=args.novel_id,
        min_frequency=min_freq,
        batch_size=batch_size,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        print(f"Dry run: {result['total_candidates']} terms qualify for review "
              f"(corpus_freq >= {min_freq})")
        if result.get("conflicts", 0):
            print(f"  {result['conflicts']} terms with translation conflicts")
        for entry in result.get("sample", [])[:20]:
            print(f"  {entry['source_term']} → {entry['target_term']} "
                  f"(freq={entry['corpus_frequency']})")
        if result.get("total_candidates", 0) > 20:
            print(f"  ... and {result['total_candidates'] - 20} more")
    else:
        print(f"Quality review complete: {result.get('reviewed', 0)} terms reviewed, "
              f"{result.get('corrected', 0)} corrections applied, "
              f"{result.get('dropped', 0)} dropped")


async def cmd_mature(args, session_factory):
    """Mature glossary using post-translation evidence from raw+translated chapters.

    Steps:
    1) Merge duplicates by source term
    2) Recompute confidence from observed source/target adherence
    3) Promote/demote tiers for auto-extracted terms based on frequency + adherence
    4) Report conflicts and low-adherence terms for manual review
    """
    import math
    from collections import defaultdict

    from sqlalchemy import select

    from src.core.models import Chapter, ChapterStatus, GlossaryEntry
    from src.modules.postprocess.analyzer import (
        compute_mature_metrics_parallel,
        is_generic_lexical_auto_term,
        split_target_variants,
    )

    novel_id = args.novel_id
    min_chapters = args.min_chapters
    dry_run = args.dry_run

    async with session_factory() as session:
        # Load all glossary entries for this novel
        result = await session.execute(
            select(GlossaryEntry)
            .where(GlossaryEntry.novel_id == novel_id)
            .order_by(GlossaryEntry.confidence.desc())
        )
        entries = list(result.scalars().all())

        if not entries:
            print("No glossary entries found for this novel.")
            return

        # Load chapter raw+translated contents for evidence counting
        ch_result = await session.execute(
            select(Chapter.chapter_number, Chapter.raw_content, Chapter.translated_content)
            .where(
                Chapter.novel_id == novel_id,
                Chapter.status == ChapterStatus.TRANSLATED,
                Chapter.raw_content != "",
                Chapter.translated_content != "",
            )
            .order_by(Chapter.chapter_number.asc())
        )
        chapter_rows = [(row[0], row[1] or "", row[2] or "") for row in ch_result.all()]

        if not chapter_rows:
            print("No translated chapters with raw+translated content found.")
            return

        # ── Step 1: Merge duplicates ──
        # Group by source_term (exact match)
        by_source: dict[str, list[GlossaryEntry]] = defaultdict(list)
        for e in entries:
            by_source[e.source_term].append(e)

        merged_count = 0
        delete_ids: list[int] = []
        for source_term, group in by_source.items():
            if len(group) < 2:
                continue
            # Sort by confidence descending — keep the best one
            group.sort(key=lambda e: e.confidence, reverse=True)
            keeper = group[0]
            if keeper.locked:
                # If the highest-confidence entry is locked, skip this group
                continue
            for dup in group[1:]:
                if dup.locked:
                    continue
                # Merge aliases
                existing_aliases = list(keeper.aliases or [])
                dup_aliases = list(dup.aliases or [])
                if dup.target_term and dup.target_term != keeper.target_term:
                    existing_aliases.append(dup.target_term)
                existing_aliases.extend(a for a in dup_aliases if a not in existing_aliases)
                keeper.aliases = existing_aliases
                delete_ids.append(dup.id)
                merged_count += 1

        # ── Step 2: Recompute confidence + tier from evidence ──
        active_entries = [e for e in entries if e.id not in delete_ids]
        if not active_entries:
            if dry_run:
                print("[DRY RUN] Nothing left after duplicate merge.")
            else:
                await session.commit()
                print("Nothing left after duplicate merge.")
            return

        # Precompute lowercase translations once for much faster repeated matching.
        analysis_rows = [(raw_text, translated_text, translated_text.lower()) for _, raw_text, translated_text in chapter_rows]

        payload_by_id: dict[int, dict] = {}
        entry_payloads: list[dict] = []
        for entry in active_entries:
            target_variants = split_target_variants(entry.target_term, entry.aliases)
            payload = {
                "id": entry.id,
                "source_term": entry.source_term or "",
                "target_variants": target_variants,
                "category": entry.category.value,
                "auto_extracted": bool(entry.auto_extracted),
            }
            payload_by_id[entry.id] = payload
            entry_payloads.append(payload)

        metrics_by_entry = compute_mature_metrics_parallel(
            chapter_rows=analysis_rows,
            entry_payloads=entry_payloads,
            jobs=args.jobs,
            chunk_size=args.chunk_size,
        )

        # Ensure all entries have a metric row.
        for entry in active_entries:
            metrics_by_entry.setdefault(
                entry.id,
                {
                    "id": entry.id,
                    "source_chapters": 0,
                    "source_occurrences": 0,
                    "target_chapters": 0,
                    "target_occurrences": 0,
                },
            )

        # Precompute denominator for normalized chapter-frequency score.
        max_source_chapters = max(
            (row["source_chapters"] for row in metrics_by_entry.values()),
            default=1,
        )
        max_source_chapters = max(1, max_source_chapters)

        promoted_count = 0
        demoted_count = 0
        confidence_updated = 0
        generic_skipped = 0
        low_adherence: list[tuple[GlossaryEntry, int, int, float, float]] = []

        for entry in active_entries:
            metrics = metrics_by_entry.get(entry.id, {})
            source_chapters = int(metrics.get("source_chapters", 0))
            source_occurrences = int(metrics.get("source_occurrences", 0))
            target_chapters = int(metrics.get("target_chapters", 0))
            target_occurrences = int(metrics.get("target_occurrences", 0))

            chapter_match_ratio = (
                target_chapters / source_chapters if source_chapters > 0 else 0.0
            )
            occurrence_match_ratio = (
                min(1.0, target_occurrences / source_occurrences)
                if source_occurrences > 0
                else 0.0
            )

            # Confidence model:
            # - Evidence frequency (how often the source term appears)
            # - Chapter-level adherence
            # - Occurrence-level adherence
            freq_score = math.log1p(source_chapters) / math.log1p(max_source_chapters)
            adherence_score = (chapter_match_ratio * 0.65) + (occurrence_match_ratio * 0.35)
            computed_confidence = round(
                max(0.05, min(0.99, 0.15 + (0.35 * freq_score) + (0.50 * adherence_score))),
                3,
            )

            # Keep locked entries conservative: never reduce manually curated confidence.
            if entry.locked:
                computed_confidence = max(entry.confidence, computed_confidence)

            if abs((entry.confidence or 0.0) - computed_confidence) >= 0.02:
                confidence_updated += 1
                if not dry_run:
                    entry.confidence = computed_confidence

            # Tier policy for post-processing:
            # - Do not change locked terms
            # - Do not demote non-auto tier-1 terms (assumed curated)
            # - Only auto-extracted terms are aggressively tier-adjusted
            payload = payload_by_id.get(entry.id, {})
            generic_lexical_noise = is_generic_lexical_auto_term(
                source_term=entry.source_term or "",
                category=payload.get("category", "other"),
                auto_extracted=bool(payload.get("auto_extracted", False)),
                source_chapters=source_chapters,
                min_chapters=min_chapters,
                target_variants=payload.get("target_variants", []),
            )

            if generic_lexical_noise and not args.include_generic_low_adherence:
                generic_skipped += 1

            if not entry.locked:
                desired_tier = entry.tier
                if entry.auto_extracted and (args.include_generic_low_adherence or not generic_lexical_noise):
                    if source_chapters >= min_chapters and chapter_match_ratio >= args.min_match_ratio:
                        desired_tier = 1
                    elif source_chapters <= 1 and chapter_match_ratio < 0.50:
                        desired_tier = 3
                    else:
                        desired_tier = 2

                if desired_tier != entry.tier:
                    if desired_tier < entry.tier:
                        promoted_count += 1
                    else:
                        demoted_count += 1
                    if not dry_run:
                        entry.tier = desired_tier

            if source_chapters >= min_chapters and chapter_match_ratio < args.min_match_ratio:
                if args.include_generic_low_adherence or not generic_lexical_noise:
                    low_adherence.append(
                        (
                            entry,
                            source_chapters,
                            target_chapters,
                            chapter_match_ratio,
                            occurrence_match_ratio,
                        )
                    )

        # ── Step 3: Flag conflicts ──
        # Same source_term, different target_term (after filtering deleted)
        by_source_active: dict[str, list[GlossaryEntry]] = defaultdict(list)
        for e in active_entries:
            by_source_active[e.source_term].append(e)

        conflicts: list[tuple[str, list[str]]] = []
        for source_term, group in by_source_active.items():
            targets = list({e.target_term for e in group})
            if len(targets) > 1:
                conflicts.append((source_term, targets))

        # ── Apply changes or show dry-run ──
        if dry_run:
            print(f"[DRY RUN] Would merge {merged_count} duplicate entries")
            print(
                "[DRY RUN] Would update confidence for "
                f"{confidence_updated} entries (evidence-weighted)"
            )
            print(
                "[DRY RUN] Would promote "
                f"{promoted_count} auto-extracted terms to tier 1 "
                f"(source >= {min_chapters} chapters and match >= {args.min_match_ratio:.2f})"
            )
            print(f"[DRY RUN] Would demote {demoted_count} terms based on low evidence/adherence")
            if not args.include_generic_low_adherence:
                print(f"[DRY RUN] Skipped {generic_skipped} generic lexical terms from strict adherence actions")
            print(f"[DRY RUN] {len(conflicts)} conflicts detected")
            print(
                f"[DRY RUN] {len(low_adherence)} high-frequency low-adherence terms "
                f"(reporting up to {args.report_limit})"
            )
        else:
            # Delete merged duplicates
            if delete_ids:
                for del_id in delete_ids:
                    entry_to_delete = await session.get(GlossaryEntry, del_id)
                    if entry_to_delete:
                        await session.delete(entry_to_delete)
            await session.commit()
            print(f"Merged {merged_count} duplicate entries")
            print(f"Updated confidence for {confidence_updated} entries (evidence-weighted)")
            print(
                f"Promoted {promoted_count} auto-extracted terms to tier 1 "
                f"(source >= {min_chapters} chapters and match >= {args.min_match_ratio:.2f})"
            )
            print(f"Demoted {demoted_count} terms based on low evidence/adherence")
            if not args.include_generic_low_adherence:
                print(f"Skipped {generic_skipped} generic lexical terms from strict adherence actions")
            print(f"{len(conflicts)} conflicts detected")
            print(
                f"{len(low_adherence)} high-frequency low-adherence terms "
                f"(reporting up to {args.report_limit})"
            )

        # Print conflict table
        if conflicts:
            print(f"\n{'─' * 60}")
            print("CONFLICTS (same source, different translations):")
            print(f"{'─' * 60}")
            for source_term, targets in conflicts:
                print(f"  {source_term}:")
                for t in targets:
                    print(f"    → {t}")
            print(f"{'─' * 60}")

        if low_adherence:
            low_adherence.sort(key=lambda item: (item[3], item[4], -item[1], item[0].source_term))
            print(f"\n{'─' * 60}")
            print("LOW-ADHERENCE TERMS (source frequent, target underused):")
            print(f"{'─' * 60}")
            for entry, src_ch, tgt_ch, ch_ratio, occ_ratio in low_adherence[: args.report_limit]:
                lock_flag = "L" if entry.locked else " "
                auto_flag = "A" if entry.auto_extracted else " "
                print(
                    f"[{lock_flag}{auto_flag}] {entry.source_term} → {entry.target_term} | "
                    f"source_ch={src_ch}, target_ch={tgt_ch}, ch_ratio={ch_ratio:.2f}, "
                    f"occ_ratio={occ_ratio:.2f}, "
                    f"tier={entry.tier}, conf={entry.confidence:.3f}"
                )
            print(f"{'─' * 60}")


def _parse_run_selector(value: str | None) -> int | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text == "latest":
        return None
    return int(text)


def _load_chapter_set_from_json(path: str | None) -> set[int]:
    if not path:
        return set()

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    numbers: set[int] = set()

    def _add(value):
        if isinstance(value, int):
            numbers.add(value)
            return
        if isinstance(value, str) and value.isdigit():
            numbers.add(int(value))

    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                for key in ("chapter", "chapter_number"):
                    if key in item:
                        _add(item[key])
            else:
                _add(item)
        return numbers

    if isinstance(payload, dict):
        for key in (
            "chapters",
            "broken_chapters",
            "marked_broken_as_scraped_chapters",
            "missing_chapters",
        ):
            values = payload.get(key)
            if isinstance(values, list):
                for item in values:
                    if isinstance(item, dict):
                        for nested in ("chapter", "chapter_number"):
                            if nested in item:
                                _add(item[nested])
                    else:
                        _add(item)
    return numbers


async def cmd_audit(args, session_factory):
    """Compatibility wrapper around postprocess scan."""
    from collections import Counter

    from src.core.config import get_config
    from src.modules.postprocess.engine import PostprocessEngine

    config = get_config()
    engine = PostprocessEngine(config, session_factory)

    scan_result = await engine.scan_novel(
        args.novel_id,
        min_length_ratio=args.min_length_ratio,
        max_length_ratio=args.max_length_ratio,
        min_raw_length_for_ratio=args.min_raw_length_for_ratio,
        cjk_sample_limit=args.cjk_sample_limit,
        duplicate_min_chars=args.duplicate_min_chars,
        jobs=args.jobs,
        chunk_size=args.chunk_size,
        mode="manual",
        created_by="audit",
    )
    run_id = int(scan_result["run_id"])

    issues = await engine.fetch_issues(
        args.novel_id,
        run_id=run_id,
        status="open_or_blocked",
        limit=100000,
    )
    issues.sort(key=lambda item: (item["chapter_number"], item["issue_type"]))
    issue_counts = Counter(item["issue_type"] for item in issues)

    print(f"Scanned {scan_result['scanned']} chapters for novel {args.novel_id}")
    print(f"Postprocess run id: {run_id}")
    print(f"Open/blocked issues: {len(issues)}")
    print(f"Blocking issues: {scan_result['blocking_count']}")
    print(f"Issue counts: {dict(issue_counts)}")

    if issues:
        print(f"\n{'─' * 60}")
        print("BROKEN / SUSPICIOUS CHAPTERS:")
        print(f"{'─' * 60}")
        for item in issues[: args.report_limit]:
            detail = item.get("details", {})
            extra = ""
            if "cjk_count" in detail:
                extra = f" | cjk={detail['cjk_count']}"
            elif "length_ratio" in detail:
                extra = f" | ratio={detail['length_ratio']:.2f}"
            elif "raw_length" in detail:
                extra = f" | raw_len={detail['raw_length']}"
            print(
                f"ch {item['chapter_number']:>5} | {item['issue_type']} | "
                f"sev={item['severity']} | status={item['status']}{extra}"
            )
        print(f"{'─' * 60}")

    fixed_json_like = 0
    if args.fix_json_like:
        fix_result = await engine.apply_code_fixes(
            args.novel_id,
            run_id=run_id,
            title_mode="source",
            fix_titles=False,
            glossary_enforce=False,
            dry_run=False,
            apply_json_unwrap=True,
        )
        fixed_json_like = int(fix_result.get("json_unwrap_updates", 0))
        print(f"Auto-fixed {fixed_json_like} JSON-like chapter outputs")

    if args.json_report:
        report_data = {
            "novel_id": args.novel_id,
            "run_id": run_id,
            "scanned": scan_result["scanned"],
            "issue_counts": dict(issue_counts),
            "open_issue_count": len(issues),
            "blocking_count": scan_result["blocking_count"],
            "json_like_fixed_count": fixed_json_like,
            "issues": issues,
            "scan_result": scan_result,
        }
        report_path = Path(args.json_report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Saved JSON report to {report_path}")


async def cmd_normalize_titles(args, session_factory):
    """Compatibility wrapper around postprocess title fix pass."""
    from src.core.config import get_config
    from src.modules.postprocess.engine import PostprocessEngine

    config = get_config()
    engine = PostprocessEngine(config, session_factory)

    scan_result = await engine.scan_novel(
        args.novel_id,
        mode="manual",
        created_by="normalize_titles",
    )
    run_id = int(scan_result["run_id"])

    fix_result = await engine.apply_code_fixes(
        args.novel_id,
        run_id=run_id,
        title_mode=args.mode,
        fix_titles=True,
        translated_number_only=args.translated_number_only,
        glossary_enforce=False,
        dry_run=args.dry_run,
        apply_json_unwrap=False,
    )

    mode_desc = "source title numbers" if args.mode == "source" else "chapter numbers"
    if args.translated_number_only:
        mode_desc += " + translated-number-only"
    prefix = "[DRY RUN] " if args.dry_run else ""
    print(f"{prefix}Normalized chapter titles for novel {args.novel_id} using {mode_desc}")
    print(f"{prefix}Updated {fix_result['title_updates']} titles")


async def cmd_postprocess(args, session_factory):
    """Postprocess command group entrypoint."""
    from src.core.config import get_config
    from src.modules.postprocess.engine import PostprocessEngine

    config = get_config()
    engine = PostprocessEngine(config, session_factory)
    action = args.postprocess_action
    run_id = _parse_run_selector(getattr(args, "run_id", None))

    if action == "scan":
        result = await engine.scan_novel(
            args.novel_id,
            run_id=run_id,
            mode=config.postprocess.mode,
            created_by="postprocess_scan",
            min_length_ratio=args.min_length_ratio,
            max_length_ratio=args.max_length_ratio,
            min_raw_length_for_ratio=args.min_raw_length_for_ratio,
            cjk_sample_limit=args.cjk_sample_limit,
            duplicate_min_chars=args.duplicate_min_chars,
            jobs=args.jobs,
            chunk_size=args.chunk_size,
        )
        print(f"Run {result['run_id']} scanned {result['scanned']} chapters")
        print(f"Issues detected: {result['issues_detected']}")
        print(f"Open: {result['open_count']} | Blocking: {result['blocking_count']}")
        print(f"By type: {result['issue_counts']}")
        if args.json_report:
            report_path = Path(args.json_report)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Saved JSON report to {report_path}")
        return

    if action == "fix":
        result = await engine.apply_code_fixes(
            args.novel_id,
            run_id=run_id,
            title_mode=args.title_mode,
            fix_titles=True,
            translated_number_only=args.translated_number_only,
            glossary_enforce=args.glossary_enforce,
            dry_run=args.dry_run,
            apply_json_unwrap=args.apply_json_unwrap,
        )
        prefix = "[DRY RUN] " if args.dry_run else ""
        print(f"{prefix}Run {result['run_id']} fix results:")
        print(
            f"{prefix}title_updates={result['title_updates']}, "
            f"glossary_replacements={result['glossary_replacements']}, "
            f"json_unwrap_updates={result['json_unwrap_updates']}, "
            f"issues_resolved={result['issues_resolved']}"
        )
        return

    if action == "restore-titles":
        exclude_chapters = _load_chapter_set_from_json(args.exclude_json)
        result = await engine.restore_titles_from_export_cache(
            args.novel_id,
            run_id=run_id,
            cache_dir=args.cache_dir,
            exclude_chapters=exclude_chapters,
            translated_only=not args.include_non_translated,
            dry_run=args.dry_run,
        )
        prefix = "[DRY RUN] " if args.dry_run else ""
        print(
            f"{prefix}Restored titles from cache for novel {args.novel_id}: "
            f"updated={result['updated']} already_matching={result['already_matching']} "
            f"missing_cache={result['missing_cache']} excluded={result['excluded']}"
        )
        print(f"{prefix}Cache dir: {result['cache_dir']} (titles={result['cache_titles']})")
        if args.json_report:
            report_path = Path(args.json_report)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"{prefix}Saved JSON report to {report_path}")
        return

    if action == "queue-reruns":
        chapter_numbers = set(args.chapters) if args.chapters else None
        result = await engine.queue_reruns(
            args.novel_id,
            run_id=run_id,
            provider_profile=args.provider_profile,
            chapter_numbers=chapter_numbers,
        )
        print(
            f"Run {result['run_id']} queued {result['queued']} reruns "
            f"using provider '{result['provider_profile']}'"
        )
        return

    if action == "run-reruns":
        chapter_numbers = set(args.chapters) if args.chapters else None
        result = await engine.run_reruns(
            args.novel_id,
            run_id=run_id,
            jobs=args.jobs,
            chapter_numbers=chapter_numbers,
        )
        print(
            f"Run {result['run_id']} rerun results: queued={result['queued']} "
            f"succeeded={result['succeeded']} failed={result['failed']} "
            f"skipped={result['skipped']} verified={result['verified']}"
        )
        return

    if action == "gate":
        strict = args.strict if args.strict is not None else None
        result = await engine.gate_novel(
            args.novel_id,
            run_id=run_id,
            strict=strict,
        )
        print(
            f"Run {result['run_id']} gate: ready={result['ready']} "
            f"open={result['open_count']} blocking={result['blocking_count']} strict={result['strict']}"
        )
        print(f"Issue counts: {result['issue_counts']}")
        return

    if action == "llm-cleanup":
        chapter_numbers = set(args.chapters) if args.chapters else None
        result = await engine.run_llm_cleanup(
            args.novel_id,
            run_id=run_id,
            provider_profile=args.provider_profile,
            chapter_numbers=chapter_numbers,
            jobs=args.jobs or config.postprocess.rerun_jobs,
        )
        print(
            f"Run {result['run_id']} LLM cleanup: "
            f"chapters={result['chapters_processed']} "
            f"fragments={result['fragments_total']} "
            f"batches={result['batches_total']} "
            f"replacements={result['replacements_applied']} "
            f"resolved={result['issues_resolved']}"
        )
        return

    if action == "proofread":
        chapter_numbers = set(args.chapters) if args.chapters else None
        result = await engine.run_proofread(
            args.novel_id,
            provider_profile=args.provider_profile,
            chapter_numbers=chapter_numbers,
            with_source=args.with_source,
            force=args.force,
            dry_run=args.dry_run,
        )
        print(
            f"Proofread: "
            f"processed={result['chapters_processed']} "
            f"cleaned={result['chapters_cleaned']} "
            f"failed={result['chapters_failed']} "
            f"skipped={result['skipped_already_proofread']}"
        )
        return

    if action == "prepare":
        result = await engine.prepare_novel(
            args.novel_id,
            provider_profile=args.provider_profile,
            jobs=args.jobs,
            export_format=args.export,
            output_dir=args.output,
            title_mode=args.title_mode,
            glossary_enforce=args.glossary_enforce,
            created_by="postprocess_prepare",
        )
        print(f"Prepare run {result['run_id']} ready={result['ready']}")
        print(f"Manifest: {result['manifest_path']}")
        if result["exported_paths"]:
            print("Exported:")
            for path in result["exported_paths"]:
                print(f"  {path}")
        return

    raise ValueError(f"Unknown postprocess action: {action}")


async def cmd_source_sync(args, session_factory):
    """Sync novel source rows from a better source file while preserving progress."""
    from src.modules.postprocess.source_sync import sync_novel_source_from_better_file

    report = await sync_novel_source_from_better_file(
        session_factory=session_factory,
        novel_id=args.novel_id,
        base_source_path=args.base_source,
        better_source_path=args.better_source,
        base_encoding=args.base_encoding,
        better_encoding=args.better_encoding,
        dry_run=args.dry_run,
        append_tail=args.append_tail,
        alignment_mode=args.alignment_mode,
        mark_changed_scraped=args.mark_changed_scraped,
        changed_similarity_threshold=args.changed_similarity_threshold,
        mark_broken_scraped=args.mark_broken_scraped,
        broken_cjk_threshold=args.broken_cjk_threshold,
        min_length_ratio=args.min_length_ratio,
        max_length_ratio=args.max_length_ratio,
        min_raw_length_for_ratio=args.min_raw_length_for_ratio,
        audit_jobs=args.audit_jobs,
        audit_chunk_size=args.audit_chunk_size,
        fuzzy_threshold=args.fuzzy_threshold,
        fuzzy_window=args.fuzzy_window,
        continuity_limit=args.continuity_limit,
        sample_limit=args.sample_limit,
    )

    prefix = "[DRY RUN] " if args.dry_run else ""
    print(
        f"{prefix}Source sync complete for novel {args.novel_id}: "
        f"changed={report['existing_rows_changed']}, "
        f"unchanged={report['existing_rows_unchanged']}, "
        f"unresolved={report['existing_rows_unresolved_count']}, "
        f"tail_inserted={report['tail_rows_inserted']}"
    )
    print(
        f"{prefix}Parsed chapters: base={report['base_parsed_chapters']} "
        f"({report['base_encoding_used']}), better={report['better_parsed_chapters']} "
        f"({report['better_encoding_used']})"
    )
    print(f"{prefix}Alignment mode: {report['alignment_mode']}")
    print(
        f"{prefix}Continuity anomalies: base={report['base_continuity_anomalies_count']}, "
        f"better={report['better_continuity_anomalies_count']}"
    )
    mapping = report.get("mapping", {})
    print(
        f"{prefix}Mapping: mapped={mapping.get('mapped', 0)} "
        f"unmapped_base={mapping.get('unmapped_base', 0)} "
        f"anchors={mapping.get('anchors', 0)} "
        f"fuzzy={mapping.get('fuzzy_segment_matches', 0)}"
    )
    print(
        f"{prefix}Source body changes: {report.get('existing_rows_body_changed_count', 0)} "
        f"(low-sim<{report.get('changed_similarity_threshold', 0.0):.2f}: "
        f"{report.get('existing_rows_low_similarity_count', 0)})"
    )
    if report.get("tail_inserted_chapter_range"):
        start, end = report["tail_inserted_chapter_range"]
        print(f"{prefix}Tail appended at DB chapters: {start}-{end}")
    print(
        f"{prefix}Marked SCRAPED: total={report.get('marked_total_as_scraped_count', 0)} "
        f"(stuck={report.get('marked_stuck_translating_as_scraped_count', 0)}, "
        f"changed={report.get('marked_changed_as_scraped_count', 0)}, "
        f"broken={report.get('marked_broken_as_scraped_count', 0)})"
    )

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"{prefix}Saved source-sync report to {report_path}")


async def cmd_run(args, session_factory):
    """Full pipeline: import → extract glossary → translate → export.

    If a novel with the same title already exists, resumes it instead
    of re-importing.
    """
    from sqlalchemy import select

    from src.core.config import get_config
    from src.core.models import Chapter, GlossaryEntry, Novel
    from src.engine.pipeline import TranslationPipeline
    from src.modules.ingest.importer import import_novel
    from src.modules.ingest.so_novel import is_http_url_source

    config = get_config()

    # Check for existing novel to resume
    novel_id = None
    async with session_factory() as session:
        is_url = is_http_url_source(args.source)
        title = args.title or (None if is_url else Path(args.source).stem)
        if title:
            result = await session.execute(
                select(Novel).where(Novel.title == title).limit(1)
            )
            existing = result.scalar_one_or_none()
            if existing:
                novel_id = existing.id
                # Count progress
                ch_result = await session.execute(
                    select(Chapter.status, func.count())
                    .where(Chapter.novel_id == novel_id)
                    .group_by(Chapter.status)
                )
                counts = {row[0].value: row[1] for row in ch_result.all()}
                translated = counts.get("translated", 0) + counts.get("exported", 0)
                total = sum(counts.values())

                glossary_count = await session.execute(
                    select(func.count()).where(GlossaryEntry.novel_id == novel_id)
                )
                n_glossary = glossary_count.scalar() or 0

                print(f"=== Resuming novel '{title}' (id={novel_id}) ===")
                print(f"  Progress: {translated}/{total} chapters translated")
                print(f"  Glossary: {n_glossary} terms")

    if novel_id is None:
        # Step 1: Import
        print("=== Step 1: Importing ===")
        novel_id = await import_novel(
            source=args.source,
            session_factory=session_factory,
            novel_title=args.title,
            site=args.site,
            so_novel_cmd=args.so_novel_cmd,
            so_novel_home=args.so_novel_home,
            so_novel_timeout_seconds=args.so_novel_timeout,
        )
        print(f"Imported novel (id={novel_id})")

    # Apply genre profile override from CLI
    if getattr(args, "genre_profile", None):
        async with session_factory() as session:
            novel = await session.get(Novel, novel_id)
            if novel and novel.genre_profile != args.genre_profile:
                novel.genre_profile = args.genre_profile
                await session.commit()
                print(f"Set genre profile to: {args.genre_profile}")

    # Step 2: Extract glossary (skip if already has terms)
    pipeline = TranslationPipeline(config, session_factory)

    async with session_factory() as session:
        glossary_count = await session.execute(
            select(func.count()).where(GlossaryEntry.novel_id == novel_id)
        )
        has_glossary = (glossary_count.scalar() or 0) > 0

    if not has_glossary:
        print("\n=== Step 2 (Phase 1): Extracting glossary ===")
        terms = await pipeline.extract_glossary(novel_id)
        print(f"Extracted {len(terms)} terms")
    else:
        print("\n=== Step 2: Glossary already exists, skipping extraction ===")

    # Step 3: Translate
    print("\n=== Step 3: Translating ===")
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(
        __import__("signal").SIGINT,
        lambda: (print("\nShutting down after current chapter..."), pipeline.request_shutdown()),
    )
    await pipeline.translate_novel(novel_id)

    # Step 4: Export
    print("\n=== Step 4: Exporting ===")
    fmt = config.output.format
    if fmt == "json":
        fmt = "markdown"  # json not an export format, fall back
    paths = await _do_export(novel_id, session_factory, args.output, fmt)
    for label, path in paths:
        print(f"Done! {label} output: {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jdengine",
        description="Webnovel Translation Engine",)
    parser.add_argument("--config", default=None, help="Config file path")
    parser.add_argument("--db", default=None, help="Database path override")
    sub = parser.add_subparsers(dest="command", required=True)

    # import
    p = sub.add_parser("import", help="Import novel from local files or so-novel URL")
    p.add_argument("source", help="Path to .txt file/folder or a novel details URL")
    p.add_argument("--title", default=None, help="Override novel title")
    p.add_argument(
        "--site",
        choices=["auto", "local", "sonovel"],
        default="auto",
        help="Import source type (default: auto)",
    )
    p.add_argument(
        "--so-novel-cmd",
        default="sonovel",
        help="so-novel executable/command (default: sonovel)",
    )
    p.add_argument(
        "--so-novel-home",
        default=None,
        help="so-novel home dir containing config.ini and rules/ (auto-detected if omitted)",
    )
    p.add_argument(
        "--so-novel-timeout",
        type=int,
        default=7200,
        help="Timeout in seconds for so-novel download (default: 7200)",
    )

    # extract
    p = sub.add_parser("extract", help="Extract glossary terms from initial chapters")
    p.add_argument("novel_id", type=int)
    p.add_argument("--chapters", type=int, default=None, help="Number of chapters to scan")
    p.add_argument(
        "--stage1-only",
        action="store_true",
        help="Run only stage-1 scan (persist raw terms, skip refinement)",
    )
    p.add_argument(
        "--stage2-only",
        action="store_true",
        help="Run only stage-2 refinement on previously scanned raw terms",
    )
    p.add_argument(
        "--max-terms",
        type=int,
        default=None,
        help="Limit stage-2 refinement to first N raw terms (for testing)",
    )
    p.add_argument(
        "--retry-failed",
        action="store_true",
        help="Clear extraction errors and retry previously failed chapters",
    )
    p.add_argument("--genre-profile", default=None, help="Override genre profile (xianxia, historical, generic)")
    p.add_argument(
        "--mode",
        choices=["two_stage", "single_smart"],
        default=None,
        help="Override extraction mode (default: from config)",
    )

    # glossary-refine
    p = sub.add_parser(
        "glossary-refine",
        help="Quality-review glossary entries using corpus-sampled context",
    )
    p.add_argument("novel_id", type=int)
    p.add_argument("--min-freq", type=int, default=None, help="Min corpus frequency for review (default: from config)")
    p.add_argument("--batch-size", type=int, default=None, help="Terms per review batch (default: from config)")
    p.add_argument("--dry-run", action="store_true", help="Show what would be reviewed without calling LLMs")
    p.add_argument("--genre-profile", default=None, help="Override genre profile (xianxia, historical, generic)")

    # summarize
    p = sub.add_parser("summarize", help="Pre-generate English chapter summaries from Chinese source")
    p.add_argument("novel_id", type=int)
    p.add_argument("--chapters", type=int, default=None, help="Number of chapters to summarize (default: all)")
    p.add_argument("--repair-cjk", action="store_true", help="Re-run LLM cleanup on summaries that still contain Chinese characters")

    # arc-summary
    p = sub.add_parser("arc-summary", help="Pre-generate arc summaries at each interval boundary")
    p.add_argument("novel_id", type=int)

    # translate
    p = sub.add_parser("translate", help="Translate all pending chapters")
    p.add_argument("novel_id", type=int)
    p.add_argument("--chapters", type=int, default=0, help="Max chapters to translate this run (default: all)")
    p.add_argument("--genre-profile", default=None, help="Override genre profile (xianxia, historical, generic)")

    # export
    p = sub.add_parser("export", help="Export translated chapters")
    p.add_argument("novel_id", type=int)
    p.add_argument("--output", default="./output", help="Output directory")
    p.add_argument("--range", default=None, help="Chapter range (e.g., 1-100)")
    p.add_argument(
        "--format",
        choices=["markdown", "epub", "both"],
        default="markdown",
        help="Export format (default: markdown)",
    )
    p.add_argument(
        "--glossary-map",
        action="store_true",
        help="Embed per-chapter glossary term pairs in markdown front matter",
    )

    # status
    p = sub.add_parser("status", help="Show novel/translation status")
    p.add_argument("novel_id", type=int, nargs="?", default=None)

    # glossary
    p = sub.add_parser("glossary", help="Show glossary for a novel")
    p.add_argument("novel_id", type=int)
    p.add_argument("--format", choices=["table", "json"], default="table")

    # mature
    p = sub.add_parser("mature", help="Mature glossary: merge duplicates, promote terms, flag conflicts")
    p.add_argument("novel_id", type=int)
    p.add_argument("--min-chapters", type=int, default=5, help="Min chapter appearances to promote to tier 1")
    p.add_argument(
        "--min-match-ratio",
        type=float,
        default=0.60,
        help="Min target/source chapter match ratio to promote auto terms (default: 0.60)",
    )
    p.add_argument(
        "--report-limit",
        type=int,
        default=30,
        help="Max low-adherence terms to print (default: 30)",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="Parallel workers for adherence scan (0=auto)",
    )
    p.add_argument(
        "--chunk-size",
        type=int,
        default=64,
        help="Entries per parallel work chunk (default: 64)",
    )
    p.add_argument(
        "--include-generic-low-adherence",
        action="store_true",
        help="Include very generic lexical terms in strict low-adherence/tier actions",
    )
    p.add_argument("--dry-run", action="store_true", help="Show what would happen without making changes")

    # audit
    p = sub.add_parser("audit", help="Post-process chapter QA: broken chapters, stray CJK, duplicates")
    p.add_argument("novel_id", type=int)
    p.add_argument(
        "--min-length-ratio",
        type=float,
        default=0.35,
        help="Flag chapter when translated/source char ratio is below this (default: 0.35)",
    )
    p.add_argument(
        "--max-length-ratio",
        type=float,
        default=6.00,
        help="Flag chapter when translated/source char ratio is above this (default: 6.00)",
    )
    p.add_argument(
        "--min-raw-length-for-ratio",
        type=int,
        default=120,
        help="Skip ratio anomaly checks below this source length (default: 120)",
    )
    p.add_argument(
        "--duplicate-min-chars",
        type=int,
        default=240,
        help="Minimum normalized chars before duplicate-group detection (default: 240)",
    )
    p.add_argument(
        "--cjk-sample-limit",
        type=int,
        default=3,
        help="Max unique CJK samples per chapter in report (default: 3)",
    )
    p.add_argument(
        "--report-limit",
        type=int,
        default=30,
        help="Max rows printed per report section (default: 30)",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="Parallel workers for chapter scan (0=auto)",
    )
    p.add_argument(
        "--chunk-size",
        type=int,
        default=128,
        help="Chapters per parallel work chunk (default: 128)",
    )
    p.add_argument(
        "--json-report",
        default=None,
        help="Optional path to write full JSON audit report",
    )
    p.add_argument(
        "--fix-json-like",
        action="store_true",
        help="Auto-fix JSON-like chapter outputs by unwrapping body text",
    )

    # normalize-titles
    p = sub.add_parser(
        "normalize-titles",
        help="Normalize chapter title numbering (source + translated)",
    )
    p.add_argument("novel_id", type=int)
    p.add_argument(
        "--mode",
        choices=["source", "chapter"],
        default="source",
        help="Use source title numbers or DB chapter numbers (default: source)",
    )
    p.add_argument(
        "--report-limit",
        type=int,
        default=20,
        help="Max preview rows to print (default: 20)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Show rewrites without committing",
    )
    p.add_argument(
        "--translated-number-only",
        action="store_true",
        help="Force translated titles to 'Chapter N' for all chapters",
    )

    # source-sync
    p = sub.add_parser(
        "source-sync",
        help="Compare base vs better source txt, sync chapter sources, and optionally append tail chapters",
    )
    p.add_argument("novel_id", type=int)
    p.add_argument("--base-source", required=True, help="Baseline source txt used for current novel")
    p.add_argument("--better-source", required=True, help="Higher-quality source txt")
    p.add_argument("--base-encoding", default="utf-8", help="Baseline source encoding (default: utf-8)")
    p.add_argument(
        "--better-encoding",
        default="auto",
        help="Better source encoding (default: auto; tries utf-8, gb18030, gbk)",
    )
    p.add_argument(
        "--fuzzy-threshold",
        type=float,
        default=0.86,
        help="Title signature fuzzy match threshold for local unresolved segments (default: 0.86)",
    )
    p.add_argument(
        "--fuzzy-window",
        type=int,
        default=64,
        help="Forward candidate window for fuzzy mapping (default: 64)",
    )
    p.add_argument(
        "--continuity-limit",
        type=int,
        default=200,
        help="Max continuity anomaly rows captured per file in report (default: 200)",
    )
    p.add_argument(
        "--sample-limit",
        type=int,
        default=80,
        help="Max sample rows included per category in report (default: 80)",
    )
    p.add_argument(
        "--no-append-tail",
        dest="append_tail",
        action="store_false",
        help="Do not append better-source tail chapters beyond current mapped frontier",
    )
    p.set_defaults(append_tail=True)
    p.add_argument(
        "--alignment-mode",
        choices=["mapped", "sequential"],
        default="mapped",
        help="Source alignment mode: mapped (signature/anchor based) or sequential (by appearance order)",
    )
    p.add_argument(
        "--mark-changed-scraped",
        action="store_true",
        help="Mark translated chapters as SCRAPED when synced source body changed with low similarity",
    )
    p.add_argument(
        "--changed-similarity-threshold",
        type=float,
        default=0.40,
        help="Low-similarity threshold for marking changed chapters SCRAPED (default: 0.40)",
    )
    p.add_argument(
        "--mark-broken-scraped",
        action="store_true",
        help="Run translation QA checks and mark broken translated chapters as SCRAPED",
    )
    p.add_argument(
        "--broken-cjk-threshold",
        type=int,
        default=20,
        help="Mark translation as broken when residual CJK chars >= this threshold (default: 20)",
    )
    p.add_argument("--min-length-ratio", type=float, default=0.35)
    p.add_argument("--max-length-ratio", type=float, default=6.0)
    p.add_argument("--min-raw-length-for-ratio", type=int, default=120)
    p.add_argument("--audit-jobs", type=int, default=0, help="Parallel workers for broken-translation audit")
    p.add_argument("--audit-chunk-size", type=int, default=128)
    p.add_argument("--dry-run", action="store_true", help="Preview only; do not write DB changes")
    p.add_argument("--report", default=None, help="Optional path for JSON report output")

    # postprocess command group
    p = sub.add_parser("postprocess", help="Postprocess workflow: scan/fix/rerun/gate/prepare")
    pp = p.add_subparsers(dest="postprocess_action", required=True)

    # postprocess scan
    s = pp.add_parser("scan", help="Scan novel for postprocess issues")
    s.add_argument("novel_id", type=int)
    s.add_argument("--run-id", default="latest", help="Run id or 'latest'")
    s.add_argument("--min-length-ratio", type=float, default=0.35)
    s.add_argument("--max-length-ratio", type=float, default=6.00)
    s.add_argument("--min-raw-length-for-ratio", type=int, default=120)
    s.add_argument("--duplicate-min-chars", type=int, default=240)
    s.add_argument("--cjk-sample-limit", type=int, default=3)
    s.add_argument("--jobs", type=int, default=0)
    s.add_argument("--chunk-size", type=int, default=128)
    s.add_argument("--json-report", default=None)

    # postprocess fix
    s = pp.add_parser("fix", help="Apply deterministic postprocess code fixes")
    s.add_argument("novel_id", type=int)
    s.add_argument("--run-id", default="latest", help="Run id or 'latest'")
    s.add_argument("--title-mode", choices=["source", "chapter"], default="source")
    s.add_argument(
        "--translated-number-only",
        action="store_true",
        help="Force translated titles to 'Chapter N' for all chapters",
    )
    s.add_argument("--glossary-enforce", action="store_true")
    s.add_argument("--apply-json-unwrap", action="store_true")
    s.add_argument("--dry-run", action="store_true")

    # postprocess restore-titles
    s = pp.add_parser(
        "restore-titles",
        help="Restore translated titles from markdown export cache (targeted, no LLM calls)",
    )
    s.add_argument("novel_id", type=int)
    s.add_argument("--run-id", default="latest", help="Run id or 'latest'")
    s.add_argument(
        "--cache-dir",
        default=None,
        help="Chapter markdown cache dir (default: output/<novel_slug>/chapters)",
    )
    s.add_argument(
        "--exclude-json",
        default=None,
        help="Optional JSON file listing chapters to skip (e.g. resume_requeue report)",
    )
    s.add_argument(
        "--include-non-translated",
        action="store_true",
        help="Also attempt restore on non-TRANSLATED chapters",
    )
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--json-report", default=None)

    # postprocess queue-reruns
    s = pp.add_parser("queue-reruns", help="Queue local reruns for rerunnable issues")
    s.add_argument("novel_id", type=int)
    s.add_argument("--run-id", default="latest", help="Run id or 'latest'")
    s.add_argument("--provider-profile", default=None)
    s.add_argument("--chapters", type=int, nargs="*", default=None)

    # postprocess run-reruns
    s = pp.add_parser("run-reruns", help="Run queued local reruns")
    s.add_argument("novel_id", type=int)
    s.add_argument("--run-id", default="latest", help="Run id or 'latest'")
    s.add_argument("--jobs", type=int, default=None)
    s.add_argument("--chapters", type=int, nargs="*", default=None)

    # postprocess llm-cleanup
    s = pp.add_parser("llm-cleanup", help="Run fragment-level LLM cleanup on residual CJK characters")
    s.add_argument("novel_id", type=int)
    s.add_argument("--run-id", default="latest", help="Run id or 'latest'")
    s.add_argument("--provider-profile", default=None, help="Provider profile (default: cleanup_provider from config)")
    s.add_argument("--jobs", type=int, default=None, help="Parallel batch jobs")
    s.add_argument("--chapters", type=int, nargs="*", default=None, help="Only process specific chapter numbers")

    # postprocess proofread
    s = pp.add_parser("proofread", help="Full-chapter CJK cleanup: send English text, replace stray Chinese")
    s.add_argument("novel_id", type=int)
    s.add_argument("--provider-profile", default=None, help="Provider profile (default: proofread_provider from config)")
    s.add_argument("--chapters", type=int, nargs="*", default=None, help="Only process specific chapter numbers")
    s.add_argument("--force", action="store_true", help="Process ALL translated chapters, not just stray_cjk issues")
    s.add_argument("--with-source", action="store_true", help="Include Chinese source text for reference")
    s.add_argument("--dry-run", action="store_true", help="Show what would be proofread without calling LLM")

    # postprocess gate
    s = pp.add_parser("gate", help="Evaluate strict postprocess readiness gate")
    s.add_argument("novel_id", type=int)
    s.add_argument("--run-id", default="latest", help="Run id or 'latest'")
    strict_group = s.add_mutually_exclusive_group()
    strict_group.add_argument("--strict", dest="strict", action="store_true")
    strict_group.add_argument("--no-strict", dest="strict", action="store_false")
    s.set_defaults(strict=None)

    # postprocess prepare
    s = pp.add_parser("prepare", help="Run full postprocess pipeline and export if ready")
    s.add_argument("novel_id", type=int)
    s.add_argument("--provider-profile", default=None)
    s.add_argument("--jobs", type=int, default=None)
    s.add_argument("--output", default=None)
    s.add_argument("--export", choices=["markdown", "epub", "both"], default="markdown")
    s.add_argument("--title-mode", choices=["source", "chapter"], default="source")
    s.add_argument("--glossary-enforce", action="store_true")

    # enrich
    p = sub.add_parser("enrich", help="Fetch and translate novel metadata (genre, synopsis, cover)")
    p.add_argument("novel_id", type=int)
    p.add_argument("--force", action="store_true", help="Re-enrich even if metadata already exists")
    p.add_argument("--skip-translate", action="store_true", help="Skip LLM translation of genre/synopsis")
    p.add_argument("--skip-cover", action="store_true", help="Skip cover image download")

    # run (full pipeline)
    p = sub.add_parser("run", help="Full pipeline: import → extract → translate → export")
    p.add_argument("source", help="Path to .txt file/folder or a novel details URL")
    p.add_argument("--title", default=None, help="Override novel title")
    p.add_argument("--output", default="./output", help="Output directory")
    p.add_argument(
        "--site",
        choices=["auto", "local", "sonovel"],
        default="auto",
        help="Import source type when source is not an existing novel id (default: auto)",
    )
    p.add_argument(
        "--so-novel-cmd",
        default="sonovel",
        help="so-novel executable/command (default: sonovel)",
    )
    p.add_argument(
        "--so-novel-home",
        default=None,
        help="so-novel home dir containing config.ini and rules/ (auto-detected if omitted)",
    )
    p.add_argument(
        "--so-novel-timeout",
        type=int,
        default=7200,
        help="Timeout in seconds for so-novel download (default: 7200)",
    )
    p.add_argument("--genre-profile", default=None, help="Override genre profile (xianxia, historical, generic)")

    # gui
    sub.add_parser("gui", help="Launch desktop GUI")

    return parser


async def run_command(args) -> None:
    """Execute a non-GUI CLI command with initialized config/db."""
    # Load config
    from src.core.config import load_config, set_config

    config = load_config(args.config)
    set_config(config)

    # Init database
    db_path = args.db or config.database.path
    session_factory = await init_db(db_path)

    try:
        handlers = {
            "import": cmd_import,
            "extract": cmd_extract,
            "summarize": cmd_summarize,
            "arc-summary": cmd_arc_summary,
            "translate": cmd_translate,
            "export": cmd_export,
            "status": cmd_status,
            "glossary": cmd_glossary,
            "glossary-refine": cmd_glossary_refine,
            "mature": cmd_mature,
            "audit": cmd_audit,
            "normalize-titles": cmd_normalize_titles,
            "source-sync": cmd_source_sync,
            "postprocess": cmd_postprocess,
            "enrich": cmd_enrich,
            "run": cmd_run,
        }
        handler = handlers[args.command]
        await handler(args, session_factory)
    finally:
        await close_db()


async def main():
    parser = build_parser()
    args = parser.parse_args()
    await run_command(args)


def cli():
    """Entry point for the jdengine command."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "gui":
        from src.ui.app import run_gui

        run_gui(config_path=args.config, db_path=args.db)
        return

    asyncio.run(run_command(args))


if __name__ == "__main__":
    cli()
