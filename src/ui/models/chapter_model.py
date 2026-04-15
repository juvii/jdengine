"""QAbstractTableModel for chapter-level progress/details."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QColor
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import Chapter
from src.ui.bridge import AsyncBridge

logger = logging.getLogger(__name__)


# Status → (dark_color, light_color)
_STATUS_COLORS = {
    "pending":     ("#555555", "#bdbdbd"),
    "scraped":     ("#666666", "#9e9e9e"),
    "translating": ("#4a9eff", "#1976d2"),
    "translated":  ("#4caf50", "#2e7d32"),
    "review":      ("#ab47bc", "#7b1fa2"),
    "exported":    ("#4caf50", "#2e7d32"),
    "error":       ("#f44336", "#c62828"),
    "skipped":     ("#333333", "#bdbdbd"),
}

STATUS_COLOR_ROLE = Qt.UserRole + 1
CHAPTER_ID_ROLE = Qt.UserRole + 2
CHAPTER_SORT_ROLE = Qt.UserRole + 3


@dataclass(slots=True)
class ChapterRow:
    chapter_id: int
    number: int
    title: str
    status: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    duration_ms: int
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hit_tokens + self.cache_miss_tokens
        return self.cache_hit_tokens / total if total > 0 else 0.0


class ChapterModel(QAbstractTableModel):
    """Model backing chapter list views."""

    HEADERS = [
        "Number", "Title", "Status", "Source Tokens", "Target Tokens",
        "Cost", "Duration", "Cache Hit %",
    ]

    COL_NUMBER = 0
    COL_TITLE = 1
    COL_STATUS = 2
    COL_TOKENS_IN = 3
    COL_TOKENS_OUT = 4
    COL_COST = 5
    COL_DURATION = 6
    COL_CACHE = 7
    SORT_ROLE = CHAPTER_SORT_ROLE

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        bridge: AsyncBridge,
        parent=None,
    ):
        super().__init__(parent)
        self._session_factory = session_factory
        self._rows: list[ChapterRow] = []
        self._novel_id: int | None = None
        self._is_dark: bool = True

        bridge.chapter_translated.connect(self._on_chapter_translated)

    def set_dark_mode(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        if self._rows:
            self.dataChanged.emit(
                self.index(0, self.COL_STATUS),
                self.index(len(self._rows) - 1, self.COL_STATUS),
                [Qt.ForegroundRole],
            )

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        if parent.isValid():
            return 0
        return len(self._rows)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        if parent.isValid():
            return 0
        return len(self.HEADERS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole):  # noqa: N802
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal and 0 <= section < len(self.HEADERS):
            return self.HEADERS[section]
        return None

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):  # noqa: N802
        if not index.isValid() or not (0 <= index.row() < len(self._rows)):
            return None

        row = self._rows[index.row()]
        col = index.column()

        if role == Qt.DisplayRole:
            if col == self.COL_NUMBER:
                return row.number
            if col == self.COL_TITLE:
                return row.title
            if col == self.COL_STATUS:
                return row.status
            if col == self.COL_TOKENS_IN:
                return f"{row.tokens_in:,}" if row.tokens_in else "—"
            if col == self.COL_TOKENS_OUT:
                return f"{row.tokens_out:,}" if row.tokens_out else "—"
            if col == self.COL_COST:
                return f"${row.cost_usd:.4f}" if row.cost_usd > 0 else "—"
            if col == self.COL_DURATION:
                return f"{row.duration_ms / 1000:.1f}s" if row.duration_ms > 0 else "—"
            if col == self.COL_CACHE:
                rate = row.cache_hit_rate
                return f"{rate * 100:.0f}%" if (row.cache_hit_tokens + row.cache_miss_tokens) > 0 else "—"

        if role == Qt.ForegroundRole and col == self.COL_STATUS:
            colors = _STATUS_COLORS.get(row.status, _STATUS_COLORS["pending"])
            return QColor(colors[0] if self._is_dark else colors[1])

        if role == CHAPTER_SORT_ROLE:
            if col == self.COL_NUMBER:
                return row.number
            if col == self.COL_TITLE:
                return (row.title or "").lower()
            if col == self.COL_STATUS:
                return row.status
            if col == self.COL_TOKENS_IN:
                return row.tokens_in
            if col == self.COL_TOKENS_OUT:
                return row.tokens_out
            if col == self.COL_COST:
                return row.cost_usd
            if col == self.COL_DURATION:
                return row.duration_ms
            if col == self.COL_CACHE:
                return row.cache_hit_rate

        if role == STATUS_COLOR_ROLE:
            colors = _STATUS_COLORS.get(row.status, _STATUS_COLORS["pending"])
            return QColor(colors[0] if self._is_dark else colors[1])

        if role == CHAPTER_ID_ROLE:
            return row.chapter_id

        if role == Qt.TextAlignmentRole and col in {
            self.COL_NUMBER, self.COL_TOKENS_IN, self.COL_TOKENS_OUT,
            self.COL_COST, self.COL_DURATION, self.COL_CACHE,
        }:
            return int(Qt.AlignRight | Qt.AlignVCenter)

        return None

    def chapter_number_at(self, row: int) -> int | None:
        if 0 <= row < len(self._rows):
            return self._rows[row].number
        return None

    def clear(self) -> None:
        self._novel_id = None
        self.beginResetModel()
        self._rows = []
        self.endResetModel()

    def _on_chapter_translated(self, novel_id: int, _chapter_num: int, _summary: str) -> None:
        if self._novel_id is not None and novel_id == self._novel_id:
            asyncio.create_task(self.refresh(novel_id))

    async def refresh(self, novel_id: int | None = None) -> None:
        """Reload chapter rows for a selected novel."""
        if novel_id is not None:
            self._novel_id = novel_id

        if self._novel_id is None:
            self.beginResetModel()
            self._rows = []
            self.endResetModel()
            return

        stmt = (
            select(Chapter)
            .where(Chapter.novel_id == self._novel_id)
            .order_by(Chapter.chapter_number)
        )

        try:
            async with self._session_factory() as session:
                result = await session.execute(stmt)
                chapters = result.scalars().all()
                rows = [
                    ChapterRow(
                        chapter_id=ch.id,
                        number=ch.chapter_number,
                        title=ch.title_original,
                        status=ch.status.value,
                        tokens_in=ch.token_count_source,
                        tokens_out=ch.token_count_target,
                        cost_usd=ch.translation_cost_usd,
                        duration_ms=ch.translation_duration_ms,
                        cache_hit_tokens=ch.cache_hit_tokens,
                        cache_miss_tokens=ch.cache_miss_tokens,
                    )
                    for ch in chapters
                ]
        except Exception:
            logger.exception("Failed to refresh ChapterModel for novel %s", self._novel_id)
            return

        self.beginResetModel()
        self._rows = rows
        self.endResetModel()
