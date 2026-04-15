"""Parallel analyzers for glossary adherence and chapter QA checks."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from src.modules.llm.response_sanitizer import is_json_like_translation

logger = logging.getLogger(__name__)

_CJK_CHAR_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]")
_CJK_WORD_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]+")
_SEPARATOR_RE = re.compile(r"\s*(?:/|\||;|；|、)\s*")
_WHITESPACE_RE = re.compile(r"\s+")
_CHAPTER_HEADING_RE = re.compile(r"^第\s*[零一二三四五六七八九十百千万〇两\d]+\s*[章节回].*$")

# Worker globals for glossary maturation metrics.
_MATURE_ROWS: list[tuple[str, str, str]] = []


def _chunked(items: list[Any], size: int) -> list[list[Any]]:
    if size <= 0:
        size = 1
    return [items[i : i + size] for i in range(0, len(items), size)]


def _normalize_spaces(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def split_target_variants(target_term: str, aliases: list | dict | None) -> list[str]:
    """Expand target term into alternate matching variants.

    Supports separators like "a / b" and alias lists/maps.
    """
    candidates: list[str] = []
    if target_term:
        candidates.append(target_term)

    if isinstance(aliases, list):
        candidates.extend(a for a in aliases if isinstance(a, str) and a.strip())
    elif isinstance(aliases, dict):
        for key, value in aliases.items():
            if isinstance(key, str) and key.strip():
                candidates.append(key)
            if isinstance(value, str) and value.strip():
                candidates.append(value)

    variants: dict[str, str] = {}
    for candidate in candidates:
        for part in _SEPARATOR_RE.split(candidate):
            normalized = _normalize_spaces(part.strip(" \t\r\n\"'`"))
            if not normalized:
                continue
            if not _CJK_CHAR_RE.search(normalized) and len(normalized) < 2:
                continue
            key = normalized if _CJK_CHAR_RE.search(normalized) else normalized.lower()
            variants[key] = normalized

    # Preserve deterministic order: longer phrases first to prefer precise matches.
    return sorted(variants.values(), key=len, reverse=True)


def _build_variant_specs(variants: list[str]) -> list[tuple[bool, str, str, re.Pattern[str] | None]]:
    specs: list[tuple[bool, str, str, re.Pattern[str] | None]] = []
    for variant in variants:
        is_cjk = bool(_CJK_CHAR_RE.search(variant))
        lowered = variant.lower()
        pattern = None
        if not is_cjk and variant and variant[0].isalnum() and variant[-1].isalnum():
            pattern = re.compile(rf"(?<![a-z0-9]){re.escape(lowered)}(?![a-z0-9])")
        specs.append((is_cjk, variant, lowered, pattern))
    return specs


def _count_target_hits(
    translated_text: str,
    translated_lower: str,
    variant_specs: list[tuple[bool, str, str, re.Pattern[str] | None]],
) -> int:
    hits_total = 0
    for is_cjk, original, lowered, boundary_pattern in variant_specs:
        if is_cjk:
            hits = translated_text.count(original)
        elif boundary_pattern is not None:
            hits = len(boundary_pattern.findall(translated_lower))
        else:
            hits = translated_lower.count(lowered)
        if hits > 0:
            hits_total += hits
    return hits_total


def _init_mature_worker(chapter_rows: list[tuple[str, str, str]]) -> None:
    global _MATURE_ROWS
    _MATURE_ROWS = chapter_rows


def _compute_mature_metrics_chunk(
    chunk: list[dict[str, Any]],
) -> list[dict[str, int]]:
    results: list[dict[str, int]] = []
    for payload in chunk:
        source_term = payload.get("source_term", "")
        target_variants = payload.get("target_variants", [])
        variant_specs = _build_variant_specs(target_variants)

        source_chapters = 0
        source_occurrences = 0
        target_chapters = 0
        target_occurrences = 0

        for raw_text, translated_text, translated_lower in _MATURE_ROWS:
            if not source_term:
                continue

            source_hits = raw_text.count(source_term)
            if source_hits <= 0:
                continue

            source_chapters += 1
            source_occurrences += source_hits

            if not variant_specs:
                continue

            target_hits = _count_target_hits(translated_text, translated_lower, variant_specs)
            if target_hits > 0:
                target_chapters += 1
                target_occurrences += target_hits

        results.append(
            {
                "id": int(payload["id"]),
                "source_chapters": source_chapters,
                "source_occurrences": source_occurrences,
                "target_chapters": target_chapters,
                "target_occurrences": target_occurrences,
            }
        )

    return results


def compute_mature_metrics_parallel(
    chapter_rows: list[tuple[str, str, str]],
    entry_payloads: list[dict[str, Any]],
    jobs: int = 0,
    chunk_size: int = 64,
) -> dict[int, dict[str, int]]:
    """Compute source/target adherence metrics for glossary entries.

    chapter_rows entries are (raw_text, translated_text, translated_lower).
    """
    if not entry_payloads:
        return {}

    tasks = _chunked(entry_payloads, chunk_size)
    cpu_total = os.cpu_count() or 1
    worker_count = jobs if jobs and jobs > 0 else min(8, cpu_total)

    merged: dict[int, dict[str, int]] = {}

    # Avoid process spin-up overhead for small workloads.
    if worker_count <= 1 or len(entry_payloads) < 300:
        _init_mature_worker(chapter_rows)
        for task in tasks:
            for row in _compute_mature_metrics_chunk(task):
                merged[row["id"]] = row
        return merged

    try:
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_init_mature_worker,
            initargs=(chapter_rows,),
        ) as executor:
            for chunk_result in executor.map(_compute_mature_metrics_chunk, tasks):
                for row in chunk_result:
                    merged[row["id"]] = row
    except Exception as e:
        logger.warning("Parallel mature scan failed, falling back to sequential: %s", e)
        _init_mature_worker(chapter_rows)
        for task in tasks:
            for row in _compute_mature_metrics_chunk(task):
                merged[row["id"]] = row

    return merged


def is_generic_lexical_auto_term(
    *,
    source_term: str,
    category: str,
    auto_extracted: bool,
    source_chapters: int,
    min_chapters: int,
    target_variants: list[str],
) -> bool:
    """Heuristic: very frequent, short OTHER terms with lowercase lexical targets.

    These are usually generic vocabulary, not canonical glossary entities.
    """
    if not auto_extracted or category != "other":
        return False

    source = (source_term or "").strip()
    if not source or not _CJK_CHAR_RE.search(source):
        return False

    if len(source) > 2:
        return False

    if source_chapters < max(25, min_chapters * 2):
        return False

    latin_variants = [v for v in target_variants if any(ch.isalpha() for ch in v)]
    if not latin_variants:
        return False

    # Proper names/titles are typically capitalized; keep those in normal flow.
    for variant in latin_variants:
        first_alpha = next((ch for ch in variant if ch.isalpha()), "")
        if first_alpha and first_alpha.isupper():
            return False

    return True


def _audit_chunk(
    payload: tuple[list[tuple[int, int, str, str, str, str, str]], float, float, int, int]
) -> list[dict[str, Any]]:
    chunk, min_ratio, max_ratio, cjk_sample_limit, min_raw_len_for_ratio = payload
    out: list[dict[str, Any]] = []

    refusal_patterns = (
        re.compile(r"\bas an ai\b"),
        re.compile(r"\bi(?:'m| am)?\s+unable to\b"),
        re.compile(r"\bi\s+(?:cannot|can't)\s+(?:assist|help|comply|provide|fulfill)\b"),
        re.compile(r"\bcannot\s+(?:assist|help|comply|provide|fulfill)\b"),
        re.compile(r"\bcan't\s+(?:assist|help|comply|provide|fulfill)\b"),
    )

    for chapter_id, chapter_number, status, title_original, raw_text, translated_text, error_message in chunk:
        title = (title_original or "").strip()
        raw = (raw_text or "").strip()
        translated = (translated_text or "").strip()

        raw_len = len(raw)
        translated_len = len(translated)
        length_ratio = (translated_len / raw_len) if raw_len > 0 else 0.0

        issues: list[str] = []
        if not translated:
            issues.append("empty_translation")

        if raw_len > 0 and raw_len < min_raw_len_for_ratio:
            issues.append("tiny_source")

        title_only_source = False
        if raw and title and _normalize_spaces(raw) == _normalize_spaces(title):
            title_only_source = True
        elif raw and raw_len <= 80 and _CHAPTER_HEADING_RE.match(raw):
            title_only_source = True
        if title_only_source:
            issues.append("title_only_source")

        if raw_len >= min_raw_len_for_ratio and translated_len > 0:
            if length_ratio < min_ratio:
                issues.append("short_translation")
            if length_ratio > max_ratio:
                issues.append("long_translation")

        if error_message and error_message.strip():
            issues.append("has_error_message")

        lowered = translated.lower()
        lead_window = lowered[:350]
        if translated and any(pattern.search(lead_window) for pattern in refusal_patterns):
            issues.append("possible_model_refusal")
        if is_json_like_translation(translated):
            issues.append("json_like_output")

        cjk_words = _CJK_WORD_RE.findall(translated)
        cjk_char_count = len(_CJK_CHAR_RE.findall(translated))
        samples: list[str] = []
        for word in cjk_words:
            if word not in samples:
                samples.append(word)
            if len(samples) >= cjk_sample_limit:
                break

        normalized = _normalize_spaces(lowered)
        fingerprint = hashlib.sha1(normalized.encode("utf-8")).hexdigest() if normalized else ""

        out.append(
            {
                "chapter_id": chapter_id,
                "chapter_number": chapter_number,
                "status": status,
                "title_original": title,
                "raw_length": raw_len,
                "translated_length": translated_len,
                "length_ratio": round(length_ratio, 4) if raw_len > 0 else 0.0,
                "cjk_count": cjk_char_count,
                "cjk_samples": samples,
                "issues": issues,
                "fingerprint": fingerprint,
                "normalized_length": len(normalized),
            }
        )

    return out


def audit_chapters_parallel(
    rows: list[tuple[int, int, str, str, str, str, str]],
    *,
    min_length_ratio: float,
    max_length_ratio: float,
    cjk_sample_limit: int,
    min_raw_length_for_ratio: int,
    jobs: int = 0,
    chunk_size: int = 128,
) -> list[dict[str, Any]]:
    """Run chapter QA checks in parallel."""
    if not rows:
        return []

    tasks = [
        (
            chunk,
            min_length_ratio,
            max_length_ratio,
            cjk_sample_limit,
            min_raw_length_for_ratio,
        )
        for chunk in _chunked(rows, chunk_size)
    ]

    cpu_total = os.cpu_count() or 1
    worker_count = jobs if jobs and jobs > 0 else min(8, cpu_total)

    merged: list[dict[str, Any]] = []
    if worker_count <= 1 or len(rows) < 250:
        for task in tasks:
            merged.extend(_audit_chunk(task))
        return merged

    try:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            for chunk_result in executor.map(_audit_chunk, tasks):
                merged.extend(chunk_result)
    except Exception as e:
        logger.warning("Parallel chapter audit failed, falling back to sequential: %s", e)
        for task in tasks:
            merged.extend(_audit_chunk(task))

    return merged


def find_duplicate_chapter_groups(
    chapter_reports: list[dict[str, Any]],
    *,
    min_chars: int = 240,
) -> list[list[int]]:
    by_fingerprint: dict[str, list[int]] = {}
    for report in chapter_reports:
        fingerprint = report.get("fingerprint")
        if not fingerprint:
            continue
        if int(report.get("normalized_length", 0)) < min_chars:
            continue
        by_fingerprint.setdefault(fingerprint, []).append(int(report["chapter_number"]))

    groups = [sorted(chapters) for chapters in by_fingerprint.values() if len(chapters) > 1]
    groups.sort(key=lambda group: (-len(group), group[0]))
    return groups


def find_missing_chapter_numbers(chapter_numbers: list[int]) -> list[int]:
    if not chapter_numbers:
        return []

    expected_start = min(chapter_numbers)
    expected_end = max(chapter_numbers)
    seen = set(chapter_numbers)
    return [num for num in range(expected_start, expected_end + 1) if num not in seen]
