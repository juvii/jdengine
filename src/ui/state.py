"""Centralized application state shared across all UI widgets.

Provides a single source of truth for novel selection, chapter navigation,
and pipeline status. Widgets subscribe to signals instead of maintaining
their own state and novel combo boxes.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal
from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import Chapter, ChapterStatus, Novel

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class NovelInfo:
    """Lightweight novel summary for sidebar display."""

    novel_id: int
    title: str
    status: str
    translated: int
    total: int
    cost_usd: float


class AppState(QObject):
    """Centralized UI state manager.

    Holds current selection state and novel list cache.  All widgets
    subscribe to signals rather than maintaining local copies.
    """

    # Selection changes
    novel_changed = Signal(int)          # novel_id
    chapter_changed = Signal(int)        # chapter_number
    novel_deselected = Signal()          # no novel selected

    # Data refreshes
    novel_list_refreshed = Signal()

    # Pipeline lifecycle
    pipeline_state_changed = Signal(int, bool)  # novel_id, is_running

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self._session_factory = session_factory

        self._current_novel_id: int | None = None
        self._current_chapter: int | None = None
        self._novels: list[NovelInfo] = []
        self._pipeline_running: dict[int, bool] = {}

    # -- Properties --

    @property
    def current_novel_id(self) -> int | None:
        return self._current_novel_id

    @property
    def current_chapter(self) -> int | None:
        return self._current_chapter

    @property
    def novels(self) -> list[NovelInfo]:
        return list(self._novels)

    def is_pipeline_running(self, novel_id: int) -> bool:
        return self._pipeline_running.get(novel_id, False)

    # -- Mutators --

    def select_novel(self, novel_id: int) -> None:
        """Set the active novel, notifying all subscribers."""
        if novel_id == self._current_novel_id:
            return
        self._current_novel_id = novel_id
        self._current_chapter = None
        self.novel_changed.emit(novel_id)

    def deselect_novel(self) -> None:
        """Clear novel selection."""
        if self._current_novel_id is None:
            return
        self._current_novel_id = None
        self._current_chapter = None
        self.novel_deselected.emit()

    def select_chapter(self, chapter_number: int) -> None:
        """Set the active chapter within the current novel."""
        if chapter_number == self._current_chapter:
            return
        self._current_chapter = chapter_number
        self.chapter_changed.emit(chapter_number)

    def set_pipeline_running(self, novel_id: int, running: bool) -> None:
        prev = self._pipeline_running.get(novel_id, False)
        self._pipeline_running[novel_id] = running
        if prev != running:
            self.pipeline_state_changed.emit(novel_id, running)

    # -- Data Loading --

    async def refresh_novels(self) -> None:
        """Reload the novel list from the database."""
        translated_case = case(
            (Chapter.status.in_([ChapterStatus.TRANSLATED, ChapterStatus.EXPORTED]), 1),
            else_=0,
        )

        stmt = (
            select(
                Novel.id,
                Novel.title,
                Novel.status,
                Novel.total_chapters,
                func.coalesce(func.sum(translated_case), 0).label("translated_count"),
                func.coalesce(func.sum(Chapter.translation_cost_usd), 0.0).label("cost_usd"),
            )
            .outerjoin(Chapter, Chapter.novel_id == Novel.id)
            .group_by(Novel.id, Novel.title, Novel.status, Novel.total_chapters)
            .order_by(Novel.id)
        )

        try:
            async with self._session_factory() as session:
                result = await session.execute(stmt)
                novels = []
                for row in result.all():
                    novels.append(
                        NovelInfo(
                            novel_id=row.id,
                            title=row.title,
                            status=row.status.value,
                            translated=int(row.translated_count or 0),
                            total=int(row.total_chapters or 0),
                            cost_usd=float(row.cost_usd or 0.0),
                        )
                    )
        except Exception:
            logger.exception("Failed to refresh novel list in AppState")
            return

        self._novels = novels
        self.novel_list_refreshed.emit()

    def schedule_refresh(self) -> None:
        """Queue a novel list refresh (fire-and-forget)."""
        asyncio.create_task(self.refresh_novels())

    def novel_info(self, novel_id: int) -> NovelInfo | None:
        """Look up a cached novel by ID."""
        for n in self._novels:
            if n.novel_id == novel_id:
                return n
        return None
