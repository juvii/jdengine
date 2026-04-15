"""Abstract scraper interface for pluggable source support."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class NovelMetadata:
    title: str
    original_title: str = ""
    author: str = ""
    source_url: str = ""
    source_site: str = ""
    total_chapters: int = 0


@dataclass
class ChapterStub:
    number: int
    title: str
    url: str = ""
    content: str | None = None  # pre-loaded content (e.g. from epub); skips offset extraction


@dataclass
class ChapterContent:
    number: int
    title: str
    content: str
    url: str = ""


class AbstractScraper(ABC):
    @abstractmethod
    async def get_novel_info(self, source: str) -> NovelMetadata:
        ...

    @abstractmethod
    async def get_chapter_list(self, source: str) -> list[ChapterStub]:
        ...

    @abstractmethod
    async def get_chapter_content(self, chapter: ChapterStub) -> ChapterContent:
        ...
