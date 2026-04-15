"""Local file importer — ingests .txt and .epub chapter dumps.

Supports three layouts:
1. Single .txt file: chapters separated by a title pattern
2. .epub file: one HTML file per chapter (sonovel format)
3. Directory: one .txt per chapter, named sequentially

Chapter title detection (txt):
- Lines matching "第X章" (Chinese chapter marker)
- Lines matching "Chapter X" or "Ch.X" or "ch X"
- Filename-based numbering as fallback
"""

import io
import logging
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.exceptions import ConfigError
from src.core.models import Chapter, ChapterStatus, Novel, NovelStatus
from src.modules.ingest.base import AbstractScraper, ChapterContent, ChapterStub, NovelMetadata

logger = logging.getLogger(__name__)

# Patterns for splitting single-file novels into chapters
_CJK_NUMS = "零一二三四五六七八九十百千万〇两"
_CHAPTER_LINE = rf"^\s*第\s*[{_CJK_NUMS}\d]+\s*[章节回].*$"
CHAPTER_PATTERNS = [
    re.compile(_CHAPTER_LINE, re.MULTILINE),
    re.compile(r"^Chapter\s+\d+.*$", re.MULTILINE | re.IGNORECASE),
    re.compile(r"^ch[\.\s]+\d+.*$", re.MULTILINE | re.IGNORECASE),
]
CHINESE_HEADING_LINE = re.compile(_CHAPTER_LINE)
CHINESE_HEADING_NUM = re.compile(r"^\s*第\s*(\d+)\s*[章节回]")
CHINESE_HEADING_PREFIX = re.compile(rf"^\s*第\s*[{_CJK_NUMS}\d]+\s*[章节回]\s*")
HEADING_PUNCT = re.compile(r"[\s\-\—_:：·,，。!?！？()（）\[\]【】<>《》\"'`]+")

# Pattern for extracting chapter number from filename
FILENAME_NUMBER = re.compile(r"(\d+)")


class LocalFileScraper(AbstractScraper):
    """Import chapters from local .txt files."""

    async def get_novel_info(self, source: str) -> NovelMetadata:
        path = Path(source)
        title = path.stem if path.is_file() else path.name
        return NovelMetadata(
            title=title,
            original_title=title,
            source_url=str(path.resolve()),
            source_site="local",
        )

    async def get_chapter_list(self, source: str) -> list[ChapterStub]:
        path = Path(source)

        if path.is_file() and path.suffix.lower() == ".epub":
            return self._split_epub(path)
        elif path.is_file():
            return self._split_single_file(path)
        elif path.is_dir():
            return self._list_directory(path)
        else:
            raise FileNotFoundError(f"Source not found: {source}")

    async def get_chapter_content(self, chapter: ChapterStub) -> ChapterContent:
        # For local files, content is loaded during chapter list parsing
        # This is a no-op; content is stored in chapter.url as a marker
        raise NotImplementedError("Local files load content during get_chapter_list")

    @staticmethod
    def _extract_arabic_heading_number(title: str) -> int | None:
        match = CHINESE_HEADING_NUM.match((title or "").strip())
        if not match:
            return None
        try:
            return int(match.group(1))
        except ValueError:
            return None

    @staticmethod
    def _heading_signature(title: str) -> str:
        suffix = CHINESE_HEADING_PREFIX.sub("", (title or "").strip())
        return HEADING_PUNCT.sub("", suffix).lower()

    def _sanitize_heading_matches(self, matches: list[re.Match[str]]) -> list[dict]:
        """Filter likely duplicate/corrupt consecutive heading lines.

        Some source dumps include malformed duplicate headings such as:
          第3367章 警告
          第6章警告
        We keep the more plausible heading and drop the malformed duplicate.
        """
        kept: list[dict] = []
        dropped = 0

        for match in matches:
            title = match.group().strip()
            current = {
                "start": match.start(),
                "end": match.end(),
                "title": title,
                "number": self._extract_arabic_heading_number(title),
                "signature": self._heading_signature(title),
            }

            if kept:
                prev = kept[-1]
                gap = current["start"] - prev["end"]
                if 0 <= gap <= 80:
                    # Exact duplicate line in close proximity.
                    if current["title"] == prev["title"]:
                        dropped += 1
                        continue

                    # Same heading suffix text with suspicious numeric truncation.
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
                                # Prefer richer number signal (usually the longer digit string).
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
            logger.warning("Filtered %d likely malformed duplicate chapter headings", dropped)

        return kept

    @staticmethod
    def _extract_html_content(html_bytes: bytes) -> tuple[str, str]:
        """Return (title, plain_text_content) from an epub chapter HTML file."""
        # Parse with ElementTree; strip namespace prefixes first
        text = html_bytes.decode("utf-8", errors="replace")
        # Remove XML namespace declarations so ElementTree doesn't choke on them
        text_clean = re.sub(r'\s+xmlns(?::\w+)?="[^"]*"', "", text)
        try:
            root = ET.fromstring(text_clean)
        except ET.ParseError:
            # Fallback: naive regex extraction
            title = re.search(r"<title[^>]*>(.*?)</title>", text, re.S)
            paras = re.findall(r"<p[^>]*>(.*?)</p>", text, re.S)
            title_str = re.sub(r"<[^>]+>", "", title.group(1)).strip() if title else ""
            content = "\n".join(re.sub(r"<[^>]+>", "", p).strip() for p in paras if p.strip())
            return title_str, content

        # Extract title from <title> tag
        ns = {"": "http://www.w3.org/1999/xhtml"}  # may or may not be present after cleanup
        title_el = root.find(".//title")
        title_str = (title_el.text or "").strip() if title_el is not None else ""

        # Extract all <p> text nodes (handles nested tags like <em>)
        paragraphs = []
        for p in root.iter("p"):
            para_text = "".join(p.itertext()).strip()
            if para_text:
                paragraphs.append(para_text)

        return title_str, "\n".join(paragraphs)

    def _split_epub(self, path: Path) -> list[ChapterStub]:
        """Extract chapters from a sonovel-style epub (one HTML file per chapter)."""
        try:
            zf = zipfile.ZipFile(path, "r")
        except zipfile.BadZipFile as e:
            raise ConfigError(f"Cannot open epub {path}: {e}")

        with zf:
            names = zf.namelist()

            # Find the OPF file via META-INF/container.xml
            opf_path = None
            if "META-INF/container.xml" in names:
                container = ET.fromstring(zf.read("META-INF/container.xml"))
                for el in container.iter():
                    if el.tag.endswith("rootfile"):
                        opf_path = el.get("full-path")
                        break

            # Build spine order from OPF, falling back to sorted html files
            html_files: list[str] = []
            if opf_path and opf_path in names:
                opf_dir = opf_path.rsplit("/", 1)[0] + "/" if "/" in opf_path else ""
                opf_xml = ET.fromstring(zf.read(opf_path))
                # Build id→href map from manifest
                id_to_href: dict[str, str] = {}
                for el in opf_xml.iter():
                    if el.tag.endswith("item"):
                        mt = el.get("media-type", "")
                        if "html" in mt or "xhtml" in mt:
                            id_to_href[el.get("id", "")] = opf_dir + el.get("href", "")
                # Follow spine order
                for el in opf_xml.iter():
                    if el.tag.endswith("itemref"):
                        href = id_to_href.get(el.get("idref", ""))
                        if href and href in names:
                            html_files.append(href)

            if not html_files:
                # Fallback: sort all html/xhtml files by name
                html_files = sorted(
                    n for n in names
                    if n.lower().endswith((".html", ".xhtml")) and "cover" not in n.lower()
                )

            chapters: list[ChapterStub] = []
            for i, html_path in enumerate(html_files):
                raw = zf.read(html_path)
                title, content = self._extract_html_content(raw)
                if not content.strip():
                    logger.debug("Skipping empty epub chapter: %s", html_path)
                    continue
                chapters.append(ChapterStub(
                    number=i + 1,
                    title=title or f"Chapter {i + 1}",
                    url=f"epub:{html_path}",
                    content=content,
                ))

        logger.info("Parsed %d chapters from epub %s", len(chapters), path.name)
        return chapters

    def _split_single_file(self, path: Path) -> list[ChapterStub]:
        """Split a single .txt file into chapters by title pattern."""
        from collections import Counter

        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            raise ConfigError(f"Source file not found: {path}")
        except PermissionError:
            raise ConfigError(f"Permission denied reading: {path}")
        except OSError as e:
            raise ConfigError(f"Cannot read source file {path}: {e}")

        chapters = []

        # Try each pattern
        for pattern in CHAPTER_PATTERNS:
            matches = list(pattern.finditer(text))
            if len(matches) >= 2:
                sanitized = self._sanitize_heading_matches(matches)
                for i, match in enumerate(sanitized):
                    start = match["start"]
                    end = sanitized[i + 1]["start"] if i + 1 < len(sanitized) else len(text)
                    title = match["title"]
                    chapters.append(ChapterStub(
                        number=i + 1,
                        title=title,
                        url=f"offset:{start}:{end}",
                    ))
                break

        # Diagnostics: detect unstable source heading numbering.
        if chapters:
            parsed = [
                self._extract_arabic_heading_number(stub.title)
                for stub in chapters
            ]
            offsets = [
                num - (i + 1)
                for i, num in enumerate(parsed)
                if num is not None
            ]
            if offsets:
                counter = Counter(offsets)
                dominant_offset, dominant_count = counter.most_common(1)[0]
                unstable = len(offsets) - dominant_count
                if unstable > max(5, int(len(offsets) * 0.01)):
                    logger.warning(
                        "Detected unstable chapter heading numbering in %s: %d/%d headings deviate "
                        "from dominant offset %+d (possible missing/malformed headings)",
                        path,
                        unstable,
                        len(offsets),
                        dominant_offset,
                    )

        # Fallback: treat the whole file as one chapter
        if not chapters:
            chapters.append(ChapterStub(number=1, title=path.stem, url=str(path)))

        return chapters

    def _list_directory(self, path: Path) -> list[ChapterStub]:
        """List .txt files in a directory as individual chapters."""
        files = sorted(path.glob("*.txt"))
        chapters = []
        for i, f in enumerate(files):
            # Try to extract chapter number from filename
            match = FILENAME_NUMBER.search(f.stem)
            number = int(match.group(1)) if match else i + 1
            chapters.append(ChapterStub(
                number=number,
                title=f.stem,
                url=str(f),
            ))
        return chapters


async def import_local_novel(
    source: str,
    session_factory: async_sessionmaker[AsyncSession],
    novel_title: str | None = None,
) -> int:
    """Import a novel from local .txt file(s) into the database.

    Returns the novel ID.
    """
    scraper = LocalFileScraper()
    path = Path(source)

    # Get metadata
    meta = await scraper.get_novel_info(source)
    if novel_title:
        meta.title = novel_title

    # Read file once — reuse for both splitting and content extraction
    # epub files carry content inside ChapterStub.content directly; no file_text needed
    file_text = None
    is_epub = path.is_file() and path.suffix.lower() == ".epub"
    if path.is_file() and not is_epub:
        logger.info("Reading %s...", source)
        try:
            file_text = path.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            raise ConfigError(f"Source file not found: {path}")
        except PermissionError:
            raise ConfigError(f"Permission denied reading: {path}")
        except OSError as e:
            raise ConfigError(f"Cannot read source file {path}: {e}")
        logger.info("Read %.1f MB, splitting into chapters...", len(file_text) / 1_048_576)

    # Parse chapters
    chapter_stubs = await scraper.get_chapter_list(source)
    meta.total_chapters = len(chapter_stubs)

    logger.info("Found %d chapters in %s", len(chapter_stubs), source)

    async with session_factory() as session:
        # Create novel
        novel = Novel(
            title=meta.title,
            original_title=meta.original_title,
            source_url=meta.source_url,
            source_site=meta.source_site,
            author=meta.author,
            total_chapters=meta.total_chapters,
            status=NovelStatus.INGESTING,
        )
        session.add(novel)
        await session.flush()  # get novel.id

        # Load and store chapters in batches to avoid holding everything in memory
        BATCH = 200
        if file_text is not None or is_epub:
            for i in range(0, len(chapter_stubs), BATCH):
                batch = chapter_stubs[i : i + BATCH]
                for stub in batch:
                    content = stub.content if stub.content is not None else _extract_content_from_offset(file_text, stub)
                    chapter = Chapter(
                        novel_id=novel.id,
                        chapter_number=stub.number,
                        title_original=stub.title,
                        raw_content=content,
                        source_url=stub.url,
                        status=ChapterStatus.SCRAPED,
                    )
                    session.add(chapter)
                await session.flush()
                if i + BATCH < len(chapter_stubs):
                    logger.info("Imported %d/%d chapters...", min(i + BATCH, len(chapter_stubs)), len(chapter_stubs))
        else:
            for i in range(0, len(chapter_stubs), BATCH):
                batch = chapter_stubs[i : i + BATCH]
                for stub in batch:
                    file_path = Path(stub.url)
                    try:
                        content = file_path.read_text(encoding="utf-8", errors="replace").strip()
                    except (FileNotFoundError, PermissionError, OSError) as e:
                        logger.warning("Skipping chapter %d (%s): %s", stub.number, file_path, e)
                        continue
                    # Remove the title line from content if it matches the stub title
                    lines = content.split("\n", 1)
                    if len(lines) > 1 and stub.title in lines[0]:
                        content = lines[1].strip()
                    chapter = Chapter(
                        novel_id=novel.id,
                        chapter_number=stub.number,
                        title_original=stub.title,
                        raw_content=content,
                        source_url=str(file_path),
                        status=ChapterStatus.SCRAPED,
                    )
                    session.add(chapter)
                await session.flush()
                if i + BATCH < len(chapter_stubs):
                    logger.info("Imported %d/%d chapters...", min(i + BATCH, len(chapter_stubs)), len(chapter_stubs))

        novel.status = NovelStatus.PENDING
        await session.commit()
        novel_id = novel.id

    logger.info("Imported novel '%s' (id=%d) with %d chapters", meta.title, novel_id, len(chapter_stubs))
    return novel_id


def _extract_content_from_offset(full_text: str, stub: ChapterStub) -> str:
    """Extract chapter content from a single file using offset markers."""
    if stub.url.startswith("offset:"):
        parts = stub.url.split(":")
        start, end = int(parts[1]), int(parts[2])
        content = full_text[start:end].strip()
        # Remove one or more leading heading lines (handles malformed duplicates).
        lines = content.splitlines()
        i = 0
        max_scan = min(3, len(lines))
        while i < max_scan and CHINESE_HEADING_LINE.match(lines[i].strip()):
            i += 1
        if i > 0:
            return "\n".join(lines[i:]).strip()
        return content
    return full_text
