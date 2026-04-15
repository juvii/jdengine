"""QAbstractTableModel for novel dashboard rows."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from sqlalchemy import and_, case, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import Chapter, ChapterQualityIssue, ChapterStatus, IssueStatus, Novel
from src.ui.bridge import AsyncBridge

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class NovelRow:
    novel_id: int
    title: str
    status: str
    translated: int
    total: int
    cost_usd: float
    postprocess_ready: bool
    blocking_issues: int


class NovelModel(QAbstractTableModel):
    """Model backing the dashboard novel table."""

    HEADERS = ["ID", "Title", "Status", "Progress", "Cost ($)", "Ready", "Blocking"]

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        bridge: AsyncBridge,
        parent=None,
    ):
        super().__init__(parent)
        self._session_factory = session_factory
        self._rows: list[NovelRow] = []

        bridge.pipeline_progress.connect(self._schedule_refresh)
        bridge.pipeline_paused.connect(self._schedule_refresh)
        bridge.pipeline_complete.connect(self._schedule_refresh)
        bridge.postprocess_complete.connect(self._schedule_refresh)
        bridge.postprocess_issues_updated.connect(self._schedule_refresh)
        bridge.novel_added.connect(self._schedule_refresh)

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
            if col == 0:
                return row.novel_id
            if col == 1:
                return row.title
            if col == 2:
                return row.status
            if col == 3:
                return f"{row.translated}/{row.total}"
            if col == 4:
                return f"{row.cost_usd:.4f}"
            if col == 5:
                return "yes" if row.postprocess_ready else "no"
            if col == 6:
                return row.blocking_issues

        if role == Qt.TextAlignmentRole and col in {0, 3, 4, 6}:
            return int(Qt.AlignRight | Qt.AlignVCenter)

        return None

    def novel_id_at(self, row: int) -> int | None:
        if 0 <= row < len(self._rows):
            return self._rows[row].novel_id
        return None

    def _schedule_refresh(self, *_: object) -> None:
        asyncio.create_task(self.refresh())

    async def refresh(self) -> None:
        """Reload novel rows with chapter progress and cost aggregates."""
        translated_case = case(
            (Chapter.status.in_([ChapterStatus.TRANSLATED, ChapterStatus.EXPORTED]), 1),
            else_=0,
        )

        issue_subq = (
            select(
                ChapterQualityIssue.novel_id.label("novel_id"),
                func.coalesce(
                    func.sum(
                        case(
                            (
                                and_(
                                    ChapterQualityIssue.status.in_([IssueStatus.OPEN, IssueStatus.BLOCKED]),
                                    ChapterQualityIssue.blocking == True,  # noqa: E712
                                ),
                                1,
                            ),
                            else_=0,
                        )
                    ),
                    0,
                ).label("blocking_issues"),
            )
            .group_by(ChapterQualityIssue.novel_id)
            .subquery()
        )

        stmt = (
            select(
                Novel.id,
                Novel.title,
                Novel.status,
                Novel.total_chapters,
                func.coalesce(func.sum(translated_case), 0).label("translated_count"),
                func.coalesce(func.sum(Chapter.translation_cost_usd), 0.0).label("cost_usd"),
                Novel.postprocess_ready,
                func.coalesce(issue_subq.c.blocking_issues, 0).label("blocking_issues"),
            )
            .outerjoin(Chapter, Chapter.novel_id == Novel.id)
            .outerjoin(issue_subq, issue_subq.c.novel_id == Novel.id)
            .group_by(
                Novel.id,
                Novel.title,
                Novel.status,
                Novel.total_chapters,
                Novel.postprocess_ready,
                issue_subq.c.blocking_issues,
            )
            .order_by(Novel.id)
        )

        try:
            async with self._session_factory() as session:
                result = await session.execute(stmt)
                rows = []
                for record in result.all():
                    rows.append(
                        NovelRow(
                            novel_id=record.id,
                            title=record.title,
                            status=record.status.value,
                            translated=int(record.translated_count or 0),
                            total=int(record.total_chapters or 0),
                            cost_usd=float(record.cost_usd or 0.0),
                            postprocess_ready=bool(record.postprocess_ready),
                            blocking_issues=int(record.blocking_issues or 0),
                        )
                    )
        except Exception:
            logger.exception("Failed to refresh NovelModel")
            return

        self.beginResetModel()
        self._rows = rows
        self.endResetModel()
