"""Async sync engine for pushing translated novels to the LNTL Payload CMS.

Used by both the CLI script (scripts/sync_to_payload.py) and the GUI sync tab.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Callable

import aiohttp
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import Chapter, ChapterStatus, GlossaryEntry, Novel

logger = logging.getLogger(__name__)


@dataclass
class SyncProgress:
    batch: int
    total_batches: int
    chapters_synced: int
    chapters_total: int
    chapters_skipped: int
    current_range: tuple[int, int]  # (from, to) chapter numbers


@dataclass
class SyncResult:
    novels_synced: int
    chapters_synced: int
    chapters_skipped: int
    chapters_failed: int
    failed_chapters: list[int]  # individual chapter IDs that failed
    errors: list[str]
    duration_seconds: float


def _normalize_novel_status(raw_status: object) -> str:
    status = str(raw_status or "").strip().lower()
    if status in {"complete", "completed"}:
        return "complete"
    return status


def _normalize_novel(novel: Novel) -> dict:
    return {
        "id": novel.id,
        "title": novel.title or "",
        "original_title": novel.original_title or "",
        "arc_summary": novel.arc_summary or "",
        "status": _normalize_novel_status(novel.status.value if novel.status else ""),
        "total_chapters": novel.total_chapters,
        "genre": novel.genre_translated or novel.genre_original or "",
        "synopsis": novel.synopsis_translated or novel.synopsis_original or "",
        "cover_url": novel.cover_url or "",
        "word_count": novel.word_count or 0,
        "completion_status": novel.completion_status or "",
        "author": novel.author or "",
        "author_romanized": novel.author_romanized or "",
    }


def _normalize_chapter(chapter: Chapter, glossary_terms: list[dict] | None = None) -> dict:
    result = {
        "id": chapter.id,
        "novel_id": chapter.novel_id,
        "chapter_number": chapter.chapter_number,
        "title_translated": chapter.title_translated or "",
        "translated_content": chapter.translated_content or "",
        "raw_content": chapter.raw_content or "",
        "token_count_target": chapter.token_count_target,
        "translation_duration_ms": chapter.translation_duration_ms,
        "translation_cost_usd": float(chapter.translation_cost_usd) if chapter.translation_cost_usd else None,
        "created_at": chapter.created_at.isoformat() if chapter.created_at else None,
        "updated_at": chapter.updated_at.isoformat() if chapter.updated_at else None,
    }
    if glossary_terms:
        result["glossary_terms"] = glossary_terms
    return result


def compute_chapter_glossary(
    raw_content: str,
    translated_content: str,
    glossary_rows: list[dict],
) -> list[dict]:
    """Match glossary entries active in a chapter.

    source_term must appear in raw_content, target_term in translated_content.
    De-duplicates by target_term (longest source_term wins), sorts longest-first.
    """
    matched: list[dict] = []
    seen_targets: set[str] = set()

    sorted_entries = sorted(glossary_rows, key=lambda e: len(e["source_term"]), reverse=True)

    for entry in sorted_entries:
        src = entry["source_term"]
        tgt = entry["target_term"]
        if src in raw_content and tgt in translated_content:
            if tgt not in seen_targets:
                seen_targets.add(tgt)
                cat = entry.get("category") or ""
                item: dict = {"s": src, "t": tgt, "c": cat}
                if entry.get("pinyin"):
                    item["p"] = entry["pinyin"]
                matched.append(item)

    return matched


class NovelSyncer:
    """Async engine for syncing a novel's translated chapters to LNTL."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        url: str,
        secret: str,
        batch_size: int = 50,
        retries: int = 2,
        timeout: int = 120,
    ):
        self._session_factory = session_factory
        self._url = url
        self._secret = secret
        self._batch_size = max(1, batch_size)
        self._retries = retries
        self._timeout = timeout
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    async def get_sync_status(self, novel_id: int) -> dict:
        """Return counts: total, translated, exportable chapters."""
        async with self._session_factory() as session:
            total = await session.scalar(
                select(func.count(Chapter.id)).where(Chapter.novel_id == novel_id)
            )
            translated = await session.scalar(
                select(func.count(Chapter.id)).where(
                    Chapter.novel_id == novel_id,
                    Chapter.status.in_([ChapterStatus.TRANSLATED, ChapterStatus.EXPORTED]),
                )
            )
            min_ch = await session.scalar(
                select(func.min(Chapter.chapter_number)).where(
                    Chapter.novel_id == novel_id,
                    Chapter.status.in_([ChapterStatus.TRANSLATED, ChapterStatus.EXPORTED]),
                )
            )
            max_ch = await session.scalar(
                select(func.max(Chapter.chapter_number)).where(
                    Chapter.novel_id == novel_id,
                    Chapter.status.in_([ChapterStatus.TRANSLATED, ChapterStatus.EXPORTED]),
                )
            )
        return {
            "total": total or 0,
            "translated": translated or 0,
            "min_chapter": min_ch,
            "max_chapter": max_ch,
        }

    async def sync_novel(
        self,
        novel_id: int,
        chapter_from: int | None = None,
        chapter_to: int | None = None,
        on_progress: Callable[[SyncProgress], None] | None = None,
        force: bool = False,
    ) -> SyncResult:
        """Sync a novel's translated chapters to LNTL.

        Queries the remote server first to skip already-synced chapters
        unless force=True. Calls on_progress per batch.
        """
        self._cancel_requested = False
        start = time.monotonic()

        # Fetch novel and glossary
        async with self._session_factory() as session:
            novel = await session.get(Novel, novel_id)
            if novel is None:
                raise ValueError(f"Novel id={novel_id} not found")
            novel_payload = _normalize_novel(novel)

            glossary_rows = await self._fetch_glossary(session, novel_id)
            chapters = await self._fetch_chapters(session, novel_id, chapter_from, chapter_to)

        if not chapters:
            return SyncResult(
                novels_synced=1,
                chapters_synced=0,
                chapters_skipped=0,
                chapters_failed=0,
                failed_chapters=[],
                errors=[],
                duration_seconds=time.monotonic() - start,
            )

        # Normalize chapters with glossary
        chapter_payloads = []
        for ch in chapters:
            terms = None
            if glossary_rows and ch.raw_content and ch.translated_content:
                terms = compute_chapter_glossary(ch.raw_content, ch.translated_content, glossary_rows)
            chapter_payloads.append(_normalize_chapter(ch, glossary_terms=terms))

        # Skip already-synced chapters
        skipped = 0
        if not force:
            remote_ids = await self._fetch_remote_babel_ids(novel_id)
            if remote_ids:
                before = len(chapter_payloads)
                chapter_payloads = [ch for ch in chapter_payloads if ch["id"] not in remote_ids]
                skipped = before - len(chapter_payloads)
                if skipped:
                    logger.info(
                        "Skipping %d already-synced chapters (%d remaining)",
                        skipped, len(chapter_payloads),
                    )

        # Push novel first (always upsert metadata)
        await self._push_payload([novel_payload], [])

        if not chapter_payloads:
            return SyncResult(
                novels_synced=1,
                chapters_synced=0,
                chapters_skipped=skipped,
                chapters_failed=0,
                failed_chapters=[],
                errors=[],
                duration_seconds=time.monotonic() - start,
            )

        # Batch and push chapters
        batches = list(self._chunked(chapter_payloads, self._batch_size))
        total_synced = 0
        failed_chapters: list[int] = []
        errors: list[str] = []

        # Rate-limit pacing: server allows 10 req/min for ingest.
        # Space requests ~7s apart to stay safely under the limit.
        _BATCH_DELAY = 7.0
        _RATE_LIMIT_BACKOFF_BASE = 15.0

        for batch_idx, batch in enumerate(batches):
            if self._cancel_requested:
                errors.append("Sync cancelled by user")
                for remaining_batch in batches[batch_idx:]:
                    for ch in remaining_batch:
                        failed_chapters.append(ch["chapter_number"])
                break

            # Pace requests (skip delay before first batch)
            if batch_idx > 0:
                await asyncio.sleep(_BATCH_DELAY)

            ch_start = batch[0]["chapter_number"]
            ch_end = batch[-1]["chapter_number"]
            success = False

            for attempt in range(1, self._retries + 2):
                try:
                    result = await self._push_payload([], batch)
                    synced = result.get("data", {}).get("chaptersSynced", 0)
                    total_synced += synced
                    success = True
                    logger.info(
                        "Batch %d/%d chapters %d-%d synced=%d (total %d)",
                        batch_idx + 1, len(batches), ch_start, ch_end,
                        synced, total_synced,
                    )
                    break
                except Exception as exc:
                    msg = f"Batch {batch_idx + 1}/{len(batches)} chapters {ch_start}-{ch_end} attempt {attempt}/{self._retries + 1}: {exc}"
                    logger.warning(msg)
                    if "429" in str(exc):
                        backoff = _RATE_LIMIT_BACKOFF_BASE * attempt
                        logger.info("Rate limited, backing off %.0fs", backoff)
                        await asyncio.sleep(backoff)
                    elif attempt < self._retries + 1:
                        await asyncio.sleep(2.0 * attempt)
                    if attempt == self._retries + 1:
                        errors.append(msg)

            if not success:
                for ch in batch:
                    failed_chapters.append(ch["chapter_number"])

            if on_progress:
                on_progress(SyncProgress(
                    batch=batch_idx + 1,
                    total_batches=len(batches),
                    chapters_synced=total_synced,
                    chapters_total=len(chapter_payloads),
                    chapters_skipped=skipped,
                    current_range=(ch_start, ch_end),
                ))

        return SyncResult(
            novels_synced=1,
            chapters_synced=total_synced,
            chapters_skipped=skipped,
            chapters_failed=len(failed_chapters),
            failed_chapters=failed_chapters,
            errors=errors,
            duration_seconds=time.monotonic() - start,
        )

    async def test_connection(self) -> tuple[bool, str]:
        """Test connection to the LNTL ingest endpoint. Returns (ok, message)."""
        try:
            async with aiohttp.ClientSession() as http:
                async with http.post(
                    self._url,
                    json={"novels": [], "chapters": []},
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self._secret}",
                    },
                    timeout=aiohttp.ClientTimeout(total=15),
                ) as resp:
                    body = await resp.json()
                    if resp.status == 200 and body.get("success"):
                        return True, "Connection successful"
                    return False, f"HTTP {resp.status}: {body}"
        except Exception as exc:
            return False, str(exc)

    async def _fetch_remote_babel_ids(self, novel_id: int) -> set[int]:
        """Query the LNTL server for jdengineIds of chapters already synced for this novel."""
        # Derive the base URL from the ingest URL
        # e.g. https://your-site.com/api/ingest/babel -> https://your-site.com/api/chapters
        base = self._url.rsplit("/api/ingest", 1)[0]
        api_url = f"{base}/api/chapters"

        remote_ids: set[int] = set()
        page = 1
        limit = 250

        try:
            async with aiohttp.ClientSession() as http:
                while True:
                    params = {
                        "where[novel.babelId][equals]": str(novel_id),
                        "limit": str(limit),
                        "page": str(page),
                        "depth": "0",
                        "select[babelId]": "true",
                    }
                    async with http.get(
                        api_url,
                        params=params,
                        headers={"Authorization": f"Bearer {self._secret}"},
                        timeout=aiohttp.ClientTimeout(total=30),
                    ) as resp:
                        if resp.status != 200:
                            logger.warning(
                                "Failed to fetch remote chapter IDs (HTTP %d), will sync all",
                                resp.status,
                            )
                            return set()
                        body = await resp.json()

                    docs = body.get("docs", [])
                    for doc in docs:
                        bid = doc.get("babelId")
                        if bid is not None:
                            remote_ids.add(int(bid))

                    if not body.get("hasNextPage"):
                        break
                    page += 1

        except Exception as exc:
            logger.warning("Could not fetch remote chapter IDs (%s), will sync all", exc)
            return set()

        logger.info("Found %d chapters already on remote for novel %d", len(remote_ids), novel_id)
        return remote_ids

    async def _push_payload(self, novels: list[dict], chapters: list[dict]) -> dict:
        """POST to the ingest endpoint and return the response JSON."""
        async with aiohttp.ClientSession() as http:
            async with http.post(
                self._url,
                json={"novels": novels, "chapters": chapters},
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._secret}",
                },
                timeout=aiohttp.ClientTimeout(total=self._timeout),
            ) as resp:
                body = await resp.json()
                if resp.status != 200 or not body.get("success"):
                    raise RuntimeError(f"HTTP {resp.status}: {json.dumps(body)}")
                return body

    async def _fetch_glossary(self, session: AsyncSession, novel_id: int) -> list[dict]:
        result = await session.execute(
            select(
                GlossaryEntry.source_term,
                GlossaryEntry.target_term,
                GlossaryEntry.category,
                GlossaryEntry.pinyin,
            ).where(GlossaryEntry.novel_id == novel_id)
        )
        return [
            {
                "source_term": row.source_term,
                "target_term": row.target_term,
                "category": row.category.value if row.category else "",
                "pinyin": row.pinyin or "",
            }
            for row in result
        ]

    async def _fetch_chapters(
        self,
        session: AsyncSession,
        novel_id: int,
        chapter_from: int | None,
        chapter_to: int | None,
    ) -> list[Chapter]:
        stmt = (
            select(Chapter)
            .where(
                Chapter.novel_id == novel_id,
                Chapter.status.in_([ChapterStatus.TRANSLATED, ChapterStatus.EXPORTED]),
            )
            .order_by(Chapter.chapter_number)
        )
        if chapter_from is not None:
            stmt = stmt.where(Chapter.chapter_number >= chapter_from)
        if chapter_to is not None:
            stmt = stmt.where(Chapter.chapter_number <= chapter_to)

        result = await session.execute(stmt)
        return list(result.scalars().all())

    @staticmethod
    def _chunked(items: list, size: int):
        for i in range(0, len(items), size):
            yield items[i : i + size]
