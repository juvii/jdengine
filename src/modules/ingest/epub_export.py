"""EPUB export — generates .epub files from translated chapters.

Uses ebooklib to build a standards-compliant EPUB3 file with
chapter XHTML documents and a glossary appendix.
"""

import logging
from pathlib import Path

from ebooklib import epub
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import Chapter, ChapterStatus, GlossaryEntry, Novel

logger = logging.getLogger(__name__)

# Minimal CSS for readable formatting
_STYLESHEET = """
body { font-family: Georgia, serif; line-height: 1.6; margin: 1em; }
h1 { font-size: 1.5em; margin-bottom: 0.5em; }
p { margin: 0.5em 0; text-indent: 1.5em; }
hr { border: none; border-top: 1px solid #ccc; margin: 1.5em 0; }
table { border-collapse: collapse; width: 100%; margin: 1em 0; }
th, td { border: 1px solid #ccc; padding: 0.4em 0.6em; text-align: left; }
th { background: #f5f5f5; }
.footer { font-size: 0.8em; color: #888; margin-top: 2em; }
"""


def _body_to_xhtml(body: str) -> str:
    """Convert plain-text translation body to simple XHTML paragraphs."""
    paragraphs = body.split("\n\n")
    parts = []
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if para == "---":
            parts.append("<hr/>")
        else:
            # Escape basic HTML entities
            para = para.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            # Preserve single newlines as <br/>
            para = para.replace("\n", "<br/>")
            parts.append(f"<p>{para}</p>")
    return "\n".join(parts)


def _build_chapter_xhtml(chapter: Chapter, novel_title: str) -> str:
    """Build full XHTML content for a chapter."""
    title = chapter.title_translated or f"Chapter {chapter.chapter_number}"
    body_html = _body_to_xhtml(chapter.translated_content or "")

    return (
        f"<h1>{title}</h1>\n"
        f"{body_html}\n"
        f'<p class="footer">Translated by JDEngine | Model: {chapter.translation_model}</p>'
    )


def _build_glossary_xhtml(entries: list[GlossaryEntry], novel_title: str) -> str:
    """Build XHTML content for glossary appendix."""
    # Group by category
    grouped: dict[str, list[GlossaryEntry]] = {}
    for entry in entries:
        cat = entry.category.value.title()
        grouped.setdefault(cat, []).append(entry)

    parts = [f"<h1>Glossary &mdash; {novel_title}</h1>"]

    for category in sorted(grouped.keys()):
        parts.append(f"<h2>{category}</h2>")
        parts.append(
            "<table>"
            "<tr><th>Chinese</th><th>Pinyin</th><th>English</th><th>Notes</th></tr>"
        )
        for e in sorted(grouped[category], key=lambda x: x.source_term):
            pinyin = e.pinyin or ""
            note = e.context_note or ""
            aliases = ""
            if e.aliases and isinstance(e.aliases, list) and e.aliases:
                aliases = f" (also: {', '.join(e.aliases)})"
            parts.append(
                f"<tr><td>{e.source_term}</td><td>{pinyin}</td>"
                f"<td>{e.target_term}</td><td>{note}{aliases}</td></tr>"
            )
        parts.append("</table>")

    return "\n".join(parts)


async def export_novel_epub(
    novel_id: int,
    session_factory: async_sessionmaker[AsyncSession],
    output_dir: str = "./output",
    chapter_range: tuple[int, int] | None = None,
) -> Path:
    """Export translated chapters as an EPUB file.

    Returns the path to the generated .epub file.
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

    # Create EPUB book
    book = epub.EpubBook()
    book.set_identifier(f"jdengine-novel-{novel_id}")
    book.set_title(novel.title)
    book.set_language("en")
    if novel.author:
        book.add_author(novel.author)

    # Add stylesheet
    style = epub.EpubItem(
        uid="style",
        file_name="style/default.css",
        media_type="text/css",
        content=_STYLESHEET.encode("utf-8"),
    )
    book.add_item(style)

    # Add chapter documents
    spine = ["nav"]
    toc = []

    for chapter in chapters:
        title = chapter.title_translated or f"Chapter {chapter.chapter_number}"
        file_name = f"ch-{chapter.chapter_number:04d}.xhtml"

        epub_chapter = epub.EpubHtml(
            title=title,
            file_name=file_name,
            lang="en",
        )
        epub_chapter.content = _build_chapter_xhtml(chapter, novel.title)
        epub_chapter.add_item(style)
        book.add_item(epub_chapter)
        spine.append(epub_chapter)
        toc.append(epub_chapter)

    # Add glossary as appendix
    if glossary:
        glossary_chapter = epub.EpubHtml(
            title="Glossary",
            file_name="glossary.xhtml",
            lang="en",
        )
        glossary_chapter.content = _build_glossary_xhtml(glossary, novel.title)
        glossary_chapter.add_item(style)
        book.add_item(glossary_chapter)
        spine.append(glossary_chapter)
        toc.append(glossary_chapter)

    # Set TOC and spine
    book.toc = toc
    book.spine = spine

    # Add navigation files
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())

    # Write EPUB file
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sanitize filename
    import re
    safe_title = re.sub(r'[<>:"/\\|?*]', "", novel.title)
    safe_title = re.sub(r"\s+", "-", safe_title.strip()).lower()[:80] or "untitled"
    epub_path = out_dir / f"{safe_title}.epub"

    epub.write_epub(str(epub_path), book)
    logger.info("Exported %d chapters to EPUB: %s", len(chapters), epub_path)

    return epub_path
