"""Corpus sentence sampling for glossary quality review.

Extracts sentence windows around term occurrences from the novel's source text,
with diverse sampling across early/mid/late chapters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class SentenceWindow:
    """A sentence containing the term plus surrounding context."""

    chapter_number: int
    text: str  # the sentence window (prev + match + next)


# Chinese sentence-ending punctuation + common separators
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？；\n])")


def _split_sentences(text: str) -> list[str]:
    """Split Chinese text into sentences."""
    parts = _SENTENCE_SPLIT.split(text)
    return [s for s in parts if s.strip()]


def sample_sentence_windows(
    term: str,
    chapters: list[tuple[int, str]],
    num_samples: int = 20,
) -> list[SentenceWindow]:
    """Sample sentence windows containing *term* from across the novel.

    Divides chapters into quartiles and samples evenly from each, so context
    spans the full novel arc (introduction → development → climax → resolution).

    Args:
        term: The Chinese source term to search for.
        chapters: List of (chapter_number, raw_content) tuples, ordered by chapter number.
        num_samples: Max windows to return (default 20, split across 4 quartiles).

    Returns:
        Up to *num_samples* SentenceWindow objects with quartile-balanced diversity.
    """
    if not chapters or not term:
        return []

    # Find all chapters that contain the term, with sentence positions
    hits: list[tuple[int, str]] = []  # (chapter_number, window_text)
    for ch_num, content in chapters:
        if term not in content:
            continue
        sentences = _split_sentences(content)
        for i, sent in enumerate(sentences):
            if term in sent:
                # Build window: prev sentence + match sentence + next sentence
                parts = []
                if i > 0:
                    parts.append(sentences[i - 1].strip())
                parts.append(sent.strip())
                if i + 1 < len(sentences):
                    parts.append(sentences[i + 1].strip())
                hits.append((ch_num, "".join(parts)))
                break  # one hit per chapter is enough

    if not hits:
        return []

    if len(hits) <= num_samples:
        return [SentenceWindow(ch, text) for ch, text in hits]

    # Quartile-balanced sampling: split hits into 4 equal buckets, sample per bucket
    indices = _quartile_sample_indices(len(hits), num_samples)
    return [SentenceWindow(hits[i][0], hits[i][1]) for i in indices]


def _quartile_sample_indices(total: int, n: int) -> list[int]:
    """Pick n indices balanced across 4 quartiles of [0, total).

    For n=20 and total=400: picks 5 from [0,100), 5 from [100,200), etc.
    Within each quartile, indices are evenly spaced.
    """
    if n >= total:
        return list(range(total))
    if n == 1:
        return [total // 2]

    num_quartiles = 4
    per_quartile = max(1, n // num_quartiles)
    # Give remainder to later quartiles (richer context as story develops)
    remainder = n - per_quartile * num_quartiles

    result: list[int] = []
    q_size = total / num_quartiles

    for q in range(num_quartiles):
        q_start = round(q * q_size)
        q_end = round((q + 1) * q_size)
        q_len = q_end - q_start
        if q_len == 0:
            continue

        # Later quartiles get +1 sample from the remainder
        quota = per_quartile + (1 if q >= num_quartiles - remainder else 0)
        quota = min(quota, q_len)

        if quota == 1:
            result.append(q_start + q_len // 2)
        else:
            step = (q_len - 1) / (quota - 1)
            for i in range(quota):
                result.append(q_start + round(i * step))

    return sorted(set(result))
