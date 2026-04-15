"""SillyTavern-inspired glossary scanner and prompt injection.

Implements 3-tier glossary with keyword scanning, recursive activation,
token budget enforcement, and SillyTavern-style prompt positioning.
"""

import logging
import re
from dataclasses import dataclass, field

from src.core.models import GlossaryCategory, GlossaryEntry

logger = logging.getLogger(__name__)

# Rough token estimation: 1 token ≈ 4 chars for English, ≈ 1.5 chars for Chinese
TOKEN_CHAR_RATIO = 4.0


def estimate_tokens(text: str) -> int:
    """Rough token count estimation."""
    if not text:
        return 0
    # Count Chinese characters (CJK Unified Ideographs range)
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    other_chars = len(text) - chinese_chars
    return int(chinese_chars / 1.5 + other_chars / TOKEN_CHAR_RATIO)


@dataclass
class ActivatedEntry:
    """A glossary entry that passed scanning, with match metadata."""

    entry: GlossaryEntry
    score: int = 0  # number of keyword matches
    activated_by: str = "constant"  # "constant", "keyword", "recursive"


@dataclass
class GlossaryBlock:
    """The assembled glossary ready for prompt injection."""

    entries: list[ActivatedEntry] = field(default_factory=list)
    token_count: int = 0

    def format_for_prompt(self) -> str:
        """Format activated entries as a structured glossary block."""
        if not self.entries:
            return ""

        # Group by category
        grouped: dict[str, list[ActivatedEntry]] = {}
        for ae in self.entries:
            cat = ae.entry.category.value.upper()
            grouped.setdefault(cat, []).append(ae)

        lines = ["[TRANSLATION GLOSSARY — Use these translations EXACTLY]"]
        for category, entries in grouped.items():
            lines.append(f"\n{category}:")
            for ae in entries:
                e = ae.entry
                note = f" ({e.context_note})" if e.context_note else ""
                aliases_str = ""
                if e.aliases:
                    alias_list = e.aliases if isinstance(e.aliases, list) else []
                    if alias_list:
                        aliases_str = f" [also: {', '.join(alias_list)}]"
                lines.append(f"- {e.source_term} → {e.target_term}{note}{aliases_str}")

        return "\n".join(lines)




# Category priority for stable glossary selection: lower = more important.
# Characters and cultivation system terms are the most critical for consistency.
_CATEGORY_PRIORITY = {
    GlossaryCategory.CHARACTER: 0,
    GlossaryCategory.RANK: 1,
    GlossaryCategory.CULTIVATION: 2,
    GlossaryCategory.FACTION: 3,
    GlossaryCategory.PLACE: 4,
    GlossaryCategory.TECHNIQUE: 5,
    GlossaryCategory.ARTIFACT: 6,
    GlossaryCategory.OTHER: 7,
}


def build_stable_glossary(
    entries: list[GlossaryEntry],
    token_budget: int,
    corpus_text: str = "",
) -> str:
    """Build a stable glossary prefix from the highest-priority entries.

    If corpus_text is provided, entries are ranked by frequency of occurrence
    across the full source corpus so the most plot-relevant terms fill the
    stable prefix. Falls back to alphabetical-within-category when corpus is
    absent. Called once per novel (not per chapter) so the resulting text is
    identical across all chapter prompts → maximizes DeepSeek prefix cache hits.
    """
    if not entries or token_budget <= 0:
        return ""

    if corpus_text:
        # Rank by corpus frequency, break ties by category priority then term
        sorted_entries = sorted(
            entries,
            key=lambda e: (
                -corpus_text.count(e.source_term),
                _CATEGORY_PRIORITY.get(e.category, 99),
                e.source_term,
            ),
        )
    else:
        # Fallback: category priority asc, source_term for determinism
        sorted_entries = sorted(
            entries,
            key=lambda e: (
                _CATEGORY_PRIORITY.get(e.category, 99),
                e.source_term,
            ),
        )

    # Group by category for formatted output
    selected: list[GlossaryEntry] = []
    tokens_used = 0
    for entry in sorted_entries:
        line = f"- {entry.source_term} → {entry.target_term}"
        if entry.context_note:
            line += f" ({entry.context_note})"
        line_tokens = estimate_tokens(line)
        if tokens_used + line_tokens > token_budget:
            break
        selected.append(entry)
        tokens_used += line_tokens

    if not selected:
        return ""

    # Format grouped by category
    grouped: dict[str, list[GlossaryEntry]] = {}
    for entry in selected:
        cat = entry.category.value.upper()
        grouped.setdefault(cat, []).append(entry)

    lines = ["[STABLE GLOSSARY — Use these translations EXACTLY]"]
    for category, cat_entries in grouped.items():
        lines.append(f"{category}:")
        for e in cat_entries:
            note = f" ({e.context_note})" if e.context_note else ""
            lines.append(f"  {e.source_term} → {e.target_term}{note}")

    return "\n".join(lines)


class GlossaryScanner:
    """Scans source text and activates relevant glossary entries.

    1. Keyword scan: activate on source_term or alias match
    2. Stickiness: recently-seen entries stay active for N chapters
    3. Recursive pass: activated content triggers more entries
    4. Budget enforcement: trim by score to fit token budget
    """

    def __init__(self, max_recursion: int = 3, sticky_chapters: int = 3):
        self.max_recursion = max_recursion
        self.sticky_chapters = sticky_chapters

    def scan(
        self,
        source_text: str,
        glossary: list[GlossaryEntry],
        token_budget: int = 800,
        current_chapter: int = 0,
    ) -> GlossaryBlock:
        """Scan source text and return activated glossary entries within budget."""
        activated: dict[int, ActivatedEntry] = {}

        # Keyword scan — match source_term and aliases against source text
        for entry in glossary:
            score = self._match_score(source_text, entry)

            # Sticky: recently-seen entries stay active for N chapters
            if score == 0 and entry.first_seen_chapter > 0:
                chapters_since = current_chapter - entry.first_seen_chapter
                if 0 < chapters_since <= self.sticky_chapters:
                    score = 1  # weak activation via stickiness

            if score > 0:
                activated[entry.id] = ActivatedEntry(
                    entry=entry, score=score, activated_by="keyword"
                )

        # Phase 3: Recursive activation
        for _depth in range(self.max_recursion):
            new_activations = {}
            # Build text from all activated entries' context notes
            activated_text = " ".join(
                ae.entry.context_note for ae in activated.values() if ae.entry.context_note
            )
            if not activated_text:
                break

            for entry in glossary:
                if entry.id in activated or entry.id in new_activations:
                    continue
                score = self._match_score(activated_text, entry)
                if score > 0:
                    new_activations[entry.id] = ActivatedEntry(
                        entry=entry, score=score, activated_by="recursive"
                    )

            if not new_activations:
                break
            activated.update(new_activations)

        # Phase 4: Budget enforcement
        return self._fit_budget(list(activated.values()), token_budget)

    def _match_score(self, text: str, entry: GlossaryEntry) -> int:
        """Count how many times the entry's terms appear in text."""
        if not text:
            return 0

        score = 0
        # Check source_term
        if entry.source_term and entry.source_term in text:
            score += text.count(entry.source_term)

        # Check aliases
        aliases = entry.aliases if isinstance(entry.aliases, list) else []
        for alias in aliases:
            if alias and alias in text:
                score += text.count(alias)

        return score

    def _fit_budget(self, entries: list[ActivatedEntry], budget: int) -> GlossaryBlock:
        """Sort by priority and trim to fit within token budget."""
        # Sort: highest score first
        entries.sort(key=lambda ae: -ae.score)

        result = []
        tokens_used = 0
        for ae in entries:
            entry_text = f"- {ae.entry.source_term} → {ae.entry.target_term} ({ae.entry.context_note})"
            entry_tokens = estimate_tokens(entry_text)
            if tokens_used + entry_tokens <= budget:
                result.append(ae)
                tokens_used += entry_tokens

        return GlossaryBlock(entries=result, token_count=tokens_used)
