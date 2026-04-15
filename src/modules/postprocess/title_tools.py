"""Title-number parsing and normalization helpers."""

from __future__ import annotations

import re

_ORIG_NUM_RE = re.compile(r"^\s*第\s*(\d+)\s*[章节回]")
_ORIG_NUM_WITH_UNIT_RE = re.compile(r"^\s*第\s*[零一二三四五六七八九十百千万〇两\d]+\s*([章节回])(\s*.*)$")
_TRANS_NUM_RE = re.compile(r"^\s*(?:chapter|ch\.?)\s*(\d+)(\s*[:：\-—]\s*.*)?\s*$", re.IGNORECASE)


def extract_original_title_number(title_original: str) -> int | None:
    match = _ORIG_NUM_RE.search((title_original or "").strip())
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def choose_display_number(chapter_number: int, title_original: str) -> int:
    """Choose chapter number for display/prompting.

    Prefer source title number when it looks plausible; otherwise fallback to DB
    chapter_number to avoid propagating obvious truncation artifacts.
    """
    parsed = extract_original_title_number(title_original)
    if parsed is None:
        return chapter_number

    chapter_digits = len(str(abs(chapter_number)))
    parsed_digits = len(str(abs(parsed)))

    # Guard against obvious truncation artifacts like 3315 -> 6 or 3416 -> 48.
    if chapter_number >= 1000 and parsed < 1000:
        return chapter_number
    if chapter_number >= 100 and parsed_digits + 2 <= chapter_digits:
        return chapter_number

    # Reject wild outliers; keep reasonable offsets from source numbering.
    if abs(parsed - chapter_number) > 400:
        return chapter_number

    return parsed


def rewrite_translated_title_number(title_translated: str, number: int) -> str:
    """Rewrite an English chapter title prefix to use the target number.

    Keeps existing suffix if title follows "Chapter N: ..." shape.
    """
    original = (title_translated or "").strip()
    match = _TRANS_NUM_RE.match(original)
    if match:
        suffix = match.group(2) or ""
        return f"Chapter {number}{suffix}".strip()

    if not original:
        return f"Chapter {number}"

    # Keep non-standard titles unchanged.
    return original


def rewrite_original_title_number(title_original: str, number: int) -> str:
    """Rewrite a source title heading number to a canonical numeric index.

    Keeps the original heading unit (章/节/回) and suffix text when available.
    """
    original = (title_original or "").strip()
    match = _ORIG_NUM_WITH_UNIT_RE.match(original)
    if match:
        unit = match.group(1)
        suffix = match.group(2) or ""
        return f"第{number}{unit}{suffix}".strip()

    if not original:
        return f"第{number}章"

    # Keep non-standard title text as-is when no heading pattern is present.
    return original
