"""Markdown export — generates .md files from translated chapters.

Each chapter gets YAML front matter for Pandoc/static-site compatibility.
Also generates glossary.md and metadata.json per novel.
"""

import json
import logging
import re
from datetime import timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import Chapter, ChapterStatus, GlossaryEntry, Novel

logger = logging.getLogger(__name__)


def _sanitize_filename(name: str, max_length: int = 80) -> str:
    """Create filesystem-safe filename."""
    clean = re.sub(r'[<>:"/\\|?*]', "", name)
    clean = re.sub(r"\s+", "-", clean.strip())
    clean = clean.lower()
    return clean[:max_length] or "untitled"


def _escape_yaml(text: str) -> str:
    """Escape text for YAML string values."""
    return text.replace('"', '\\"').replace("\n", " ")


def _compute_chapter_glossary(
    raw_content: str,
    translated_content: str,
    glossary: list[GlossaryEntry],
) -> list[dict]:
    """Match glossary entries active in a chapter for front-matter embedding.

    Mirrors ChapterViewWidget._apply_glossary_highlighting() logic:
    source_term must appear in raw_content, target_term in translated_content.
    De-duplicates by target_term (longest source_term wins), sorts longest-first.
    """
    matched = []
    seen_targets: set[str] = set()

    # Pre-sort longest source_term first so first-seen wins dedup
    sorted_entries = sorted(glossary, key=lambda e: len(e.source_term), reverse=True)

    for entry in sorted_entries:
        if entry.source_term in raw_content and entry.target_term in translated_content:
            if entry.target_term not in seen_targets:
                seen_targets.add(entry.target_term)
                matched.append(entry)

    return [
        {
            "s": e.source_term,
            "t": e.target_term,
            "c": e.category.value if hasattr(e.category, "value") else str(e.category),
            **({"p": e.pinyin} if e.pinyin else {}),
        }
        for e in matched
    ]


def _format_chapter_md(
    chapter: Chapter,
    novel_title: str,
    include_front_matter: bool = True,
    include_notes: bool = True,
    glossary_terms: list[dict] | None = None,
) -> str:
    """Generate markdown content for a single translated chapter."""
    parts = []

    if include_front_matter:
        translated_at = ""
        if chapter.updated_at:
            dt = chapter.updated_at
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            translated_at = dt.isoformat()

        title = chapter.title_translated or f"Chapter {chapter.chapter_number}"
        slug = _sanitize_filename(f"ch-{chapter.chapter_number}-{title}")

        front_matter = (
            f"---\n"
            f'title: "{_escape_yaml(title)}"\n'
            f'original_title: "{_escape_yaml(chapter.title_original)}"\n'
            f'novel: "{_escape_yaml(novel_title)}"\n'
            f"chapter_number: {chapter.chapter_number}\n"
            f'slug: "{slug}"\n'
            f"order: {chapter.chapter_number}\n"
            f"draft: false\n"
            f'translator: "{chapter.translation_model}"\n'
            f'translated_at: "{translated_at}"\n'
        )
        if glossary_terms:
            front_matter += f"glossary_terms: {json.dumps(glossary_terms, ensure_ascii=False)}\n"
        front_matter += "---\n"
        parts.append(front_matter)

    # Heading
    title = chapter.title_translated or f"Chapter {chapter.chapter_number}"
    parts.append(f"# {title}\n")
    parts.append("---\n")

    # Body
    body = chapter.translated_content or ""
    parts.append(body)

    # Footer
    parts.append(f"\n---\n*Translated by JDEngine | Model: {chapter.translation_model}*\n")

    return "\n".join(parts)


def _format_glossary_md(entries: list[GlossaryEntry], novel_title: str) -> str:
    """Generate a glossary markdown file."""
    parts = [f"# Glossary — {novel_title}\n"]

    # Group by category
    grouped: dict[str, list[GlossaryEntry]] = {}
    for entry in entries:
        cat = entry.category.value.title()
        grouped.setdefault(cat, []).append(entry)

    for category in sorted(grouped.keys()):
        parts.append(f"\n## {category}\n")
        parts.append("| Chinese | Pinyin | English | Notes |")
        parts.append("|---------|--------|---------|-------|")
        for e in sorted(grouped[category], key=lambda x: x.source_term):
            pinyin = e.pinyin or ""
            note = e.context_note or ""
            aliases = ""
            if e.aliases and isinstance(e.aliases, list) and e.aliases:
                aliases = f" (also: {', '.join(e.aliases)})"
            parts.append(f"| {e.source_term} | {pinyin} | {e.target_term} | {note}{aliases} |")

    return "\n".join(parts) + "\n"


def _format_index_md(novel: Novel, chapter_count: int, glossary_count: int) -> str:
    """Generate a top-level index.md with novel metadata for Astro collection landing page."""
    title = novel.title or "Untitled"
    original = novel.original_title or ""
    author = novel.author or "Unknown"

    parts = [
        "---",
        f'title: "{_escape_yaml(title)}"',
        f'original_title: "{_escape_yaml(original)}"',
        f'author: "{_escape_yaml(author)}"',
        f"total_chapters: {novel.total_chapters}",
        f"translated_chapters: {chapter_count}",
        f"glossary_entries: {glossary_count}",
        "draft: false",
        "---",
        "",
        f"# {title}",
        "",
    ]
    if original:
        parts.append(f"*Original title: {original}*\n")
    parts.append(f"**Author:** {author}\n")
    parts.append(f"**Chapters:** {chapter_count}/{novel.total_chapters} translated\n")

    return "\n".join(parts)


async def export_novel(
    novel_id: int,
    session_factory: async_sessionmaker[AsyncSession],
    output_dir: str = "./output",
    include_front_matter: bool = True,
    include_notes: bool = True,
    chapter_range: tuple[int, int] | None = None,
    include_glossary_map: bool = False,
) -> Path:
    """Export translated chapters as markdown files.

    Returns the path to the novel's output directory.
    """
    async with session_factory() as session:
        novel = await session.get(Novel, novel_id)
        if not novel:
            raise ValueError(f"Novel {novel_id} not found")

        # Query translated chapters
        query = (
            select(Chapter)
            .where(
                Chapter.novel_id == novel_id,
                Chapter.status == ChapterStatus.TRANSLATED,
            )
            .order_by(Chapter.chapter_number)
        )
        if chapter_range:
            query = query.where(
                Chapter.chapter_number >= chapter_range[0],
                Chapter.chapter_number <= chapter_range[1],
            )
        result = await session.execute(query)
        chapters = list(result.scalars().all())

        # Query glossary
        glossary_result = await session.execute(
            select(GlossaryEntry)
            .where(GlossaryEntry.novel_id == novel_id)
            .order_by(GlossaryEntry.category, GlossaryEntry.source_term)
        )
        glossary = list(glossary_result.scalars().all())

    if not chapters:
        logger.warning("No translated chapters to export for novel %d", novel_id)
        return Path(output_dir)

    # Create output directory
    novel_slug = _sanitize_filename(novel.title)
    novel_dir = Path(output_dir) / novel_slug
    chapters_dir = novel_dir / "chapters"
    try:
        chapters_dir.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        raise OSError(f"Permission denied creating output directory: {chapters_dir}")
    except OSError as e:
        raise OSError(f"Cannot create output directory {chapters_dir}: {e}")

    # Write chapter files
    for chapter in chapters:
        title_slug = _sanitize_filename(chapter.title_translated or f"ch-{chapter.chapter_number}")
        filename = f"ch-{chapter.chapter_number:04d}_{title_slug}.md"
        filepath = chapters_dir / filename

        glossary_terms = None
        if include_glossary_map and glossary:
            glossary_terms = _compute_chapter_glossary(
                chapter.raw_content or "",
                chapter.translated_content or "",
                glossary,
            )

        content = _format_chapter_md(
            chapter, novel.title, include_front_matter, include_notes, glossary_terms
        )
        try:
            filepath.write_text(content, encoding="utf-8")
        except OSError as e:
            logger.error("Failed to write chapter %d to %s: %s", chapter.chapter_number, filepath, e)
            continue
    logger.info("Exported %d chapters to %s", len(chapters), chapters_dir)

    # Write glossary
    if glossary:
        glossary_content = _format_glossary_md(glossary, novel.title)
        try:
            (novel_dir / "glossary.md").write_text(glossary_content, encoding="utf-8")
            logger.info("Exported glossary with %d entries", len(glossary))
        except OSError as e:
            logger.error("Failed to write glossary: %s", e)

    # Write metadata
    metadata = {
        "title": novel.title,
        "original_title": novel.original_title,
        "author": novel.author,
        "total_chapters": novel.total_chapters,
        "exported_chapters": len(chapters),
        "glossary_entries": len(glossary),
        "source": novel.source_site,
        "glossary_map_enabled": include_glossary_map,
    }
    try:
        (novel_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except OSError as e:
        logger.error("Failed to write metadata.json: %s", e)

    # Write index.md for Astro content collection landing page
    index_content = _format_index_md(novel, len(chapters), len(glossary))
    try:
        (novel_dir / "index.md").write_text(index_content, encoding="utf-8")
    except OSError as e:
        logger.error("Failed to write index.md: %s", e)

    return novel_dir