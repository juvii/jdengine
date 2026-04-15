"""Source continuity audit and source-sync utilities.

Compares a baseline source text against a better source text, aligns chapters,
updates existing novel chapter source fields safely, and optionally appends
new tail chapters while preserving translation progress on existing rows.
"""

from __future__ import annotations

import bisect
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import Chapter, ChapterStatus, Novel, NovelStatus

logger = logging.getLogger(__name__)

_CJK_NUMS = "零一二三四五六七八九十百千万〇两"
_CHAPTER_LINE = re.compile(rf"^\s*第\s*[{_CJK_NUMS}\d]+\s*[章节回].*$", re.MULTILINE)
_CHAPTER_NUM = re.compile(r"^\s*第\s*(\d+)\s*[章节回]")
_CHAPTER_PREFIX = re.compile(rf"^\s*第\s*[{_CJK_NUMS}\d]+\s*[章节回]\s*")
_HEADING_PUNCT = re.compile(r"[\s\-\—_:：·,，。!?！？()（）\[\]【】<>《》\"'`]+")

_DEFAULT_BETTER_ENCODINGS = ("utf-8", "gb18030", "gbk")


@dataclass(slots=True)
class ParsedChapter:
    index: int
    title: str
    heading_number: int | None
    signature: str
    body: str
    start: int
    end: int


def _extract_heading_number(title: str) -> int | None:
    match = _CHAPTER_NUM.match((title or "").strip())
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _heading_signature(title: str) -> str:
    suffix = _CHAPTER_PREFIX.sub("", (title or "").strip())
    return _HEADING_PUNCT.sub("", suffix).lower()


def _sanitize_heading_matches(matches: list[re.Match[str]]) -> list[dict[str, Any]]:
    """Filter likely malformed duplicate heading lines in close proximity."""
    kept: list[dict[str, Any]] = []
    dropped = 0

    for match in matches:
        title = match.group().strip()
        current = {
            "start": match.start(),
            "end": match.end(),
            "title": title,
            "number": _extract_heading_number(title),
            "signature": _heading_signature(title),
        }

        if kept:
            prev = kept[-1]
            gap = current["start"] - prev["end"]
            if 0 <= gap <= 80:
                if current["title"] == prev["title"]:
                    dropped += 1
                    continue
                if current["signature"] and current["signature"] == prev["signature"]:
                    prev_num = prev["number"]
                    cur_num = current["number"]
                    if prev_num is not None and cur_num is not None:
                        prev_digits = str(prev_num)
                        cur_digits = str(cur_num)
                        truncated_like = abs(len(prev_digits) - len(cur_digits)) >= 2
                        if (
                            prev_digits.endswith(cur_digits)
                            or cur_digits.endswith(prev_digits)
                            or truncated_like
                        ):
                            if len(cur_digits) > len(prev_digits):
                                kept[-1] = current
                            dropped += 1
                            continue
                    elif prev_num is None and cur_num is not None:
                        kept[-1] = current
                        dropped += 1
                        continue
                    elif prev_num is not None and cur_num is None:
                        dropped += 1
                        continue

        kept.append(current)

    if dropped > 0:
        logger.warning("Source sync: filtered %d likely malformed duplicate headings", dropped)

    return kept


def _read_text_with_fallback(path: Path, encoding: str = "auto") -> tuple[str, str]:
    if encoding and encoding.lower() not in {"", "auto"}:
        return path.read_text(encoding=encoding, errors="replace"), encoding

    errors: list[str] = []
    for candidate in _DEFAULT_BETTER_ENCODINGS:
        try:
            text = path.read_text(encoding=candidate, errors="strict")
            return text, candidate
        except UnicodeError as exc:
            errors.append(f"{candidate}: {exc.__class__.__name__}")
            continue

    # Final fallback: still load text for best-effort diagnostics.
    text = path.read_text(encoding="utf-8", errors="replace")
    logger.warning(
        "Source sync: falling back to utf-8 replacement for %s after failed decodes (%s)",
        path,
        ", ".join(errors),
    )
    return text, "utf-8-replace"


def parse_source_file(
    path: str | Path,
    *,
    encoding: str = "auto",
    sanitize_headings: bool,
) -> tuple[list[ParsedChapter], str]:
    source_path = Path(path)
    text, used_encoding = _read_text_with_fallback(source_path, encoding=encoding)
    matches = list(_CHAPTER_LINE.finditer(text))
    if sanitize_headings:
        sanitized = _sanitize_heading_matches(matches)
        items = []
        for item in sanitized:
            items.append(item)
    else:
        items = [
            {
                "start": match.start(),
                "end": match.end(),
                "title": match.group().strip(),
                "number": _extract_heading_number(match.group().strip()),
                "signature": _heading_signature(match.group().strip()),
            }
            for match in matches
        ]

    chapters: list[ParsedChapter] = []
    for i, item in enumerate(items):
        start = int(item["start"])
        end = int(items[i + 1]["start"]) if i + 1 < len(items) else len(text)
        chunk = text[start:end].strip()
        lines = chunk.splitlines()
        line_idx = 0
        max_scan = min(3, len(lines))
        while line_idx < max_scan and _CHAPTER_LINE.match(lines[line_idx].strip()):
            line_idx += 1
        body = "\n".join(lines[line_idx:]).strip()
        chapters.append(
            ParsedChapter(
                index=i + 1,
                title=str(item["title"]),
                heading_number=item["number"],
                signature=str(item["signature"]),
                body=body,
                start=start,
                end=end,
            )
        )

    return chapters, used_encoding


def continuity_anomalies(chapters: list[ParsedChapter], *, limit: int = 200) -> list[dict[str, int]]:
    numbers = [chapter.heading_number for chapter in chapters]
    anomalies: list[dict[str, int]] = []
    prev = None
    for idx, num in enumerate(numbers, start=1):
        if num is None:
            continue
        if prev is not None and num != prev + 1:
            anomalies.append(
                {
                    "index": idx,
                    "previous_heading": prev,
                    "current_heading": num,
                    "delta": num - prev,
                }
            )
        prev = num
        if len(anomalies) >= limit:
            break
    return anomalies


def _longest_increasing_pairs(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """LIS by second coordinate while preserving first-coordinate order."""
    if not pairs:
        return []

    tails: list[int] = []
    tails_idx: list[int] = []
    prev_idx = [-1] * len(pairs)

    for i, (_a, b) in enumerate(pairs):
        pos = bisect.bisect_left(tails, b)
        if pos == len(tails):
            tails.append(b)
            tails_idx.append(i)
        else:
            tails[pos] = b
            tails_idx[pos] = i
        if pos > 0:
            prev_idx[i] = tails_idx[pos - 1]

    chain: list[tuple[int, int]] = []
    idx = tails_idx[-1]
    while idx != -1:
        chain.append(pairs[idx])
        idx = prev_idx[idx]
    chain.reverse()
    return chain


def build_chapter_mapping(
    base_chapters: list[ParsedChapter],
    better_chapters: list[ParsedChapter],
    *,
    fuzzy_threshold: float = 0.86,
    fuzzy_window: int = 64,
) -> tuple[dict[int, int], dict[str, int]]:
    """Map base chapter index -> better chapter index using ordered anchors + local matching."""
    mapping: dict[int, int] = {}

    base_sigs = [chapter.signature for chapter in base_chapters]
    better_sigs = [chapter.signature for chapter in better_chapters]
    base_counts = Counter(sig for sig in base_sigs if sig)
    better_counts = Counter(sig for sig in better_sigs if sig)

    better_unique_pos = {
        chapter.signature: chapter.index
        for chapter in better_chapters
        if chapter.signature and better_counts[chapter.signature] == 1
    }
    candidate_pairs = [
        (chapter.index, better_unique_pos[chapter.signature])
        for chapter in base_chapters
        if chapter.signature
        and base_counts[chapter.signature] == 1
        and better_counts[chapter.signature] == 1
    ]
    candidate_pairs.sort(key=lambda item: item[0])
    anchors = _longest_increasing_pairs(candidate_pairs)

    anchor_base = [0] + [a for a, _b in anchors] + [len(base_chapters) + 1]
    anchor_better = [0] + [b for _a, b in anchors] + [len(better_chapters) + 1]
    used_better: set[int] = set()
    exact_matches = 0
    heading_matches = 0
    fuzzy_matches = 0

    for segment_idx in range(len(anchor_base) - 1):
        base_start = anchor_base[segment_idx]
        base_end = anchor_base[segment_idx + 1]
        better_start = anchor_better[segment_idx]
        better_end = anchor_better[segment_idx + 1]

        if base_start > 0 and better_start > 0:
            mapping[base_start] = better_start
            used_better.add(better_start)

        if base_end <= base_start + 1:
            continue

        better_positions: dict[str, list[int]] = defaultdict(list)
        better_num_positions: dict[int, list[int]] = defaultdict(list)
        for idx in range(better_start + 1, better_end):
            better_ch = better_chapters[idx - 1]
            sig = better_ch.signature
            if sig:
                better_positions[sig].append(idx)
            if better_ch.heading_number is not None:
                better_num_positions[int(better_ch.heading_number)].append(idx)

        cursor = better_start + 1
        segment_unmapped: list[int] = []
        for base_idx in range(base_start + 1, base_end):
            if base_idx in mapping:
                cursor = mapping[base_idx] + 1
                continue
            sig = base_chapters[base_idx - 1].signature
            if not sig:
                segment_unmapped.append(base_idx)
                continue

            chosen = None
            for pos in better_positions.get(sig, []):
                if pos >= cursor and pos not in used_better:
                    chosen = pos
                    break

            if chosen is None:
                heading_number = base_chapters[base_idx - 1].heading_number
                if heading_number is not None:
                    for pos in better_num_positions.get(int(heading_number), []):
                        if pos >= cursor and pos not in used_better:
                            chosen = pos
                            break

            if chosen is None:
                segment_unmapped.append(base_idx)
                continue

            mapping[base_idx] = chosen
            used_better.add(chosen)
            cursor = chosen + 1
            if better_chapters[chosen - 1].signature == sig:
                exact_matches += 1
            else:
                heading_matches += 1

        if not segment_unmapped:
            continue

        # Fuzzy rescue inside the same monotonic segment.
        for base_idx in segment_unmapped:
            sig = base_chapters[base_idx - 1].signature
            if not sig:
                continue
            search_start = max(better_start + 1, cursor)
            search_end = min(better_end - 1, search_start + fuzzy_window - 1)
            if search_start > search_end:
                continue

            best_pos = None
            best_score = 0.0
            for candidate in range(search_start, search_end + 1):
                if candidate in used_better:
                    continue
                cand_sig = better_chapters[candidate - 1].signature
                if not cand_sig:
                    continue
                score = SequenceMatcher(None, sig, cand_sig).ratio()
                if score > best_score:
                    best_score = score
                    best_pos = candidate

            if best_pos is None or best_score < fuzzy_threshold:
                continue

            mapping[base_idx] = best_pos
            used_better.add(best_pos)
            cursor = best_pos + 1
            fuzzy_matches += 1

    stats = {
        "anchors": len(anchors),
        "anchor_candidates": len(candidate_pairs),
        "mapped": len(mapping),
        "exact_segment_matches": exact_matches,
        "heading_segment_matches": heading_matches,
        "fuzzy_segment_matches": fuzzy_matches,
        "unmapped_base": len(base_chapters) - len(mapping),
        "mapped_better_max_index": max(mapping.values()) if mapping else 0,
    }
    return mapping, stats


def _is_tiny_or_title_only(title: str, body: str, *, tiny_threshold: int = 20) -> bool:
    clean_title = (title or "").strip()
    clean_body = (body or "").strip()
    if len(clean_body) <= tiny_threshold:
        return True
    if clean_title and clean_body == clean_title:
        return True
    if clean_title and clean_body.startswith(clean_title) and len(clean_body) <= len(clean_title) + 4:
        return True
    return False


def _normalize_for_compare(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").strip())


def _quick_body_similarity(old_body: str, new_body: str, *, window: int = 1800) -> float:
    """Cheap similarity proxy for large chapter bodies.

    Uses head/tail SequenceMatcher plus length ratio to detect major drift
    without expensive full-document diffing.
    """
    old = (old_body or "").strip()
    new = (new_body or "").strip()
    if not old and not new:
        return 1.0
    if not old or not new:
        return 0.0

    old_head = old[:window]
    new_head = new[:window]
    old_tail = old[-window:] if len(old) > window else old
    new_tail = new[-window:] if len(new) > window else new

    head_ratio = SequenceMatcher(None, old_head, new_head).ratio()
    tail_ratio = SequenceMatcher(None, old_tail, new_tail).ratio()
    len_ratio = min(len(old), len(new)) / max(len(old), len(new))
    return (head_ratio * 0.4) + (tail_ratio * 0.4) + (len_ratio * 0.2)


async def sync_novel_source_from_better_file(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    novel_id: int,
    base_source_path: str,
    better_source_path: str,
    base_encoding: str = "utf-8",
    better_encoding: str = "auto",
    dry_run: bool = False,
    append_tail: bool = True,
    alignment_mode: str = "mapped",
    mark_changed_scraped: bool = False,
    changed_similarity_threshold: float = 0.40,
    mark_broken_scraped: bool = False,
    broken_cjk_threshold: int = 20,
    min_length_ratio: float = 0.35,
    max_length_ratio: float = 6.0,
    min_raw_length_for_ratio: int = 120,
    audit_jobs: int = 0,
    audit_chunk_size: int = 128,
    fuzzy_threshold: float = 0.86,
    fuzzy_window: int = 64,
    continuity_limit: int = 200,
    sample_limit: int = 80,
) -> dict[str, Any]:
    """Sync novel source rows from a higher-quality source file."""
    base_path = Path(base_source_path)
    better_path = Path(better_source_path)
    if alignment_mode not in {"mapped", "sequential"}:
        raise ValueError(f"Unsupported alignment_mode={alignment_mode!r}")
    if not base_path.exists() and alignment_mode == "mapped":
        raise FileNotFoundError(f"Base source file not found: {base_path}")
    if not better_path.exists():
        raise FileNotFoundError(f"Better source file not found: {better_path}")

    better_chapters, better_used_encoding = parse_source_file(
        better_path,
        encoding=better_encoding,
        sanitize_headings=True,
    )
    if alignment_mode == "mapped":
        base_chapters, base_used_encoding = parse_source_file(
            base_path,
            encoding=base_encoding,
            sanitize_headings=False,
        )
        mapping, mapping_stats = build_chapter_mapping(
            base_chapters,
            better_chapters,
            fuzzy_threshold=fuzzy_threshold,
            fuzzy_window=fuzzy_window,
        )
    else:
        # Sequential mode: trust chapter order, ignore declared chapter numbers.
        base_chapters = []
        base_used_encoding = "n/a-sequential"
        mapping = {}
        mapping_stats = {
            "anchors": 0,
            "anchor_candidates": 0,
            "mapped": 0,
            "exact_segment_matches": 0,
            "heading_segment_matches": 0,
            "fuzzy_segment_matches": 0,
            "unmapped_base": 0,
            "mapped_better_max_index": 0,
        }

    base_anomalies = continuity_anomalies(base_chapters, limit=continuity_limit)
    better_anomalies = continuity_anomalies(better_chapters, limit=continuity_limit)

    changed_rows = 0
    unchanged_rows = 0
    unresolved_rows: list[int] = []
    tiny_after_sync: list[int] = []
    body_changed_rows: list[int] = []
    low_similarity_rows: list[int] = []
    low_similarity_scores: dict[int, float] = {}
    updated_samples: list[dict[str, Any]] = []
    inserted_samples: list[dict[str, Any]] = []
    inserted_tail_count = 0
    inserted_tail_range: tuple[int, int] | None = None
    marked_due_changed: set[int] = set()
    marked_due_broken: set[int] = set()
    marked_due_stuck: set[int] = set()
    broken_detected: set[int] = set()

    async with session_factory() as session:
        chapters_result = await session.execute(
            select(Chapter)
            .where(Chapter.novel_id == novel_id)
            .order_by(Chapter.chapter_number.asc())
        )
        db_chapters = list(chapters_result.scalars().all())
        if not db_chapters:
            raise ValueError(f"Novel {novel_id} has no chapters in DB")

        db_by_number = {int(ch.chapter_number): ch for ch in db_chapters}
        db_numbers = sorted(db_by_number.keys())
        expected_count = len(db_numbers)
        sync_prefix = f"sync:{better_path.name}#idx"
        existing_sync_indices: set[int] = set()
        for existing in db_chapters:
            source_ref = (existing.source_url or "").strip()
            if not source_ref.startswith(sync_prefix):
                continue
            tail = source_ref[len(sync_prefix) :]
            if not tail.isdigit():
                continue
            existing_sync_indices.add(int(tail))

        if alignment_mode == "mapped" and expected_count != len(base_chapters):
            logger.warning(
                "Source sync: DB chapter count (%d) differs from parsed base source count (%d). "
                "Will map by shared 1..min range only.",
                expected_count,
                len(base_chapters),
            )

        if alignment_mode == "sequential":
            shared_count = min(expected_count, len(better_chapters))
            mapping = {chapter_number: chapter_number for chapter_number in range(1, shared_count + 1)}
            mapping_stats.update(
                {
                    "mapped": len(mapping),
                    "unmapped_base": max(0, expected_count - len(mapping)),
                    "mapped_better_max_index": max(mapping.values()) if mapping else 0,
                }
            )
        else:
            shared_count = min(expected_count, len(base_chapters))

        for chapter_number in range(1, shared_count + 1):
            chapter = db_by_number.get(chapter_number)
            if chapter is None:
                continue

            better_index = mapping.get(chapter_number)
            if better_index is None:
                unresolved_rows.append(chapter_number)
                if _is_tiny_or_title_only(chapter.title_original or "", chapter.raw_content or ""):
                    tiny_after_sync.append(chapter_number)
                continue

            better = better_chapters[better_index - 1]
            new_title = better.title.strip()
            new_body = better.body.strip()
            if _is_tiny_or_title_only(new_title, new_body):
                tiny_after_sync.append(chapter_number)
                unresolved_rows.append(chapter_number)
                continue

            old_title = (chapter.title_original or "").strip()
            old_body = (chapter.raw_content or "").strip()
            if old_title == new_title and old_body == new_body:
                unchanged_rows += 1
                continue

            body_changed = _normalize_for_compare(old_body) != _normalize_for_compare(new_body)
            similarity = _quick_body_similarity(old_body, new_body) if body_changed else 1.0
            if body_changed:
                body_changed_rows.append(chapter_number)
                if similarity < changed_similarity_threshold:
                    low_similarity_rows.append(chapter_number)
                    low_similarity_scores[chapter_number] = similarity
            changed_rows += 1
            if len(updated_samples) < sample_limit:
                updated_samples.append(
                    {
                        "chapter_number": chapter_number,
                        "base_to_better_index": better_index,
                        "old_title": old_title,
                        "new_title": new_title,
                        "old_len": len(old_body),
                        "new_len": len(new_body),
                        "body_changed": body_changed,
                        "body_similarity": round(similarity, 4),
                    }
                )
            if not dry_run:
                chapter.title_original = new_title
                chapter.raw_content = new_body
                chapter.source_url = f"sync:{better_path.name}#idx{better_index}"

        mapped_better_max = mapping_stats.get("mapped_better_max_index", 0)
        if append_tail and mapped_better_max < len(better_chapters):
            next_number = max(db_numbers) + 1
            inserted_start = next_number
            for better_index in range(mapped_better_max + 1, len(better_chapters) + 1):
                better = better_chapters[better_index - 1]
                if _is_tiny_or_title_only(better.title, better.body):
                    continue
                if better_index in existing_sync_indices:
                    continue
                inserted_tail_count += 1
                if len(inserted_samples) < sample_limit:
                    inserted_samples.append(
                        {
                            "chapter_number": next_number,
                            "better_index": better_index,
                            "title": better.title,
                            "raw_len": len(better.body),
                        }
                    )
                if not dry_run:
                    session.add(
                        Chapter(
                            novel_id=novel_id,
                            chapter_number=next_number,
                            source_url=f"sync:{better_path.name}#idx{better_index}",
                            title_original=better.title,
                            raw_content=better.body,
                            status=ChapterStatus.SCRAPED,
                        )
                    )
                existing_sync_indices.add(better_index)
                next_number += 1

            if inserted_tail_count > 0:
                inserted_tail_range = (inserted_start, next_number - 1)
                novel = await session.get(Novel, novel_id)
                if novel and not dry_run:
                    novel.total_chapters = next_number - 1

        # Recover any stale TRANSLATING rows so resume can pick them up.
        for chapter in db_chapters:
            if chapter.status == ChapterStatus.TRANSLATING:
                marked_due_stuck.add(int(chapter.chapter_number))
                if not dry_run:
                    chapter.status = ChapterStatus.SCRAPED
                    chapter.error_message = "Recovered stale TRANSLATING state by source-sync"

        if mark_changed_scraped and body_changed_rows:
            for chapter_number in sorted(set(low_similarity_rows)):
                chapter = db_by_number.get(chapter_number)
                if chapter is None:
                    continue
                if not (chapter.translated_content or "").strip():
                    continue
                marked_due_changed.add(chapter_number)
                if not dry_run:
                    chapter.status = ChapterStatus.SCRAPED
                    chapter.error_message = "Source body changed by source-sync; queued for retranslation"

        if mark_broken_scraped:
            from src.modules.postprocess.analyzer import audit_chapters_parallel

            audit_rows: list[tuple[int, int, str, str, str, str, str]] = []
            for chapter in db_chapters:
                translated = (chapter.translated_content or "").strip()
                if not translated:
                    continue
                status_text = chapter.status.value if isinstance(chapter.status, ChapterStatus) else str(chapter.status)
                audit_rows.append(
                    (
                        int(chapter.id),
                        int(chapter.chapter_number),
                        status_text,
                        chapter.title_original or "",
                        chapter.raw_content or "",
                        translated,
                        chapter.error_message or "",
                    )
                )

            reports = audit_chapters_parallel(
                audit_rows,
                min_length_ratio=min_length_ratio,
                max_length_ratio=max_length_ratio,
                cjk_sample_limit=3,
                min_raw_length_for_ratio=min_raw_length_for_ratio,
                jobs=audit_jobs,
                chunk_size=audit_chunk_size,
            )
            for report in reports:
                issues = set(report.get("issues", []))
                is_broken = (
                    "empty_translation" in issues
                    or "json_like_output" in issues
                    or "possible_model_refusal" in issues
                    or "short_translation" in issues
                    or "long_translation" in issues
                    or int(report.get("cjk_count", 0)) >= broken_cjk_threshold
                )
                if not is_broken:
                    continue
                chapter_number = int(report["chapter_number"])
                broken_detected.add(chapter_number)
                chapter = db_by_number.get(chapter_number)
                if chapter is None:
                    continue
                if not (chapter.translated_content or "").strip():
                    continue
                marked_due_broken.add(chapter_number)
                if not dry_run:
                    chapter.status = ChapterStatus.SCRAPED
                    chapter.error_message = "Broken translation detected by source-sync; queued for retranslation"

        if not dry_run:
            pending_result = await session.execute(
                select(func.count()).where(
                    Chapter.novel_id == novel_id,
                    Chapter.status.in_([ChapterStatus.SCRAPED, ChapterStatus.PENDING, ChapterStatus.ERROR]),
                )
            )
            pending_count = int(pending_result.scalar() or 0)
            novel = await session.get(Novel, novel_id)
            if novel is not None and pending_count > 0:
                novel.status = NovelStatus.PAUSED
            await session.commit()

    report = {
        "novel_id": novel_id,
        "dry_run": dry_run,
        "alignment_mode": alignment_mode,
        "base_source": str(base_path),
        "better_source": str(better_path),
        "base_encoding_used": base_used_encoding,
        "better_encoding_used": better_used_encoding,
        "base_parsed_chapters": len(base_chapters),
        "better_parsed_chapters": len(better_chapters),
        "base_continuity_anomalies_count": len(base_anomalies),
        "better_continuity_anomalies_count": len(better_anomalies),
        "base_continuity_anomalies_sample": base_anomalies,
        "better_continuity_anomalies_sample": better_anomalies,
        "mapping": mapping_stats,
        "existing_rows_changed": changed_rows,
        "existing_rows_unchanged": unchanged_rows,
        "existing_rows_body_changed_count": len(set(body_changed_rows)),
        "existing_rows_body_changed_sample": sorted(set(body_changed_rows))[:sample_limit],
        "existing_rows_low_similarity_count": len(set(low_similarity_rows)),
        "existing_rows_low_similarity_sample": sorted(set(low_similarity_rows))[:sample_limit],
        "changed_similarity_threshold": changed_similarity_threshold,
        "existing_rows_unresolved_count": len(unresolved_rows),
        "existing_rows_unresolved_sample": unresolved_rows[:sample_limit],
        "tiny_or_title_only_after_sync_count": len(tiny_after_sync),
        "tiny_or_title_only_after_sync_sample": tiny_after_sync[:sample_limit],
        "tail_rows_inserted": inserted_tail_count,
        "tail_inserted_chapter_range": inserted_tail_range,
        "marked_stuck_translating_as_scraped_count": len(marked_due_stuck),
        "marked_stuck_translating_as_scraped_sample": sorted(marked_due_stuck)[:sample_limit],
        "marked_changed_as_scraped_count": len(marked_due_changed),
        "marked_changed_as_scraped_sample": sorted(marked_due_changed)[:sample_limit],
        "marked_changed_similarity_sample": [
            {"chapter": chapter, "score": round(low_similarity_scores.get(chapter, 0.0), 4)}
            for chapter in sorted(marked_due_changed)[:sample_limit]
        ],
        "broken_detected_count": len(broken_detected),
        "broken_detected_sample": sorted(broken_detected)[:sample_limit],
        "marked_broken_as_scraped_count": len(marked_due_broken),
        "marked_broken_as_scraped_sample": sorted(marked_due_broken)[:sample_limit],
        "marked_total_as_scraped_count": len(marked_due_stuck | marked_due_changed | marked_due_broken),
        "marked_total_as_scraped_sample": sorted(marked_due_stuck | marked_due_changed | marked_due_broken)[:sample_limit],
        "updated_samples": updated_samples,
        "inserted_samples": inserted_samples,
    }
    return report
