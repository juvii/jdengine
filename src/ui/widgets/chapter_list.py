"""Chapter list widget with full metrics table, status filtering, and sorting.

Displays all chapters for the selected novel with per-chapter metrics.
Double-click a chapter to open it in the Reader tab.
"""

from __future__ import annotations

import asyncio
import logging

from PySide6.QtCore import Qt, Signal, QSortFilterProxyModel
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableView,
    QVBoxLayout,
    QWidget,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.ui.bridge import AsyncBridge
from src.ui.models.chapter_model import ChapterModel

logger = logging.getLogger(__name__)


class _StatusFilterProxy(QSortFilterProxyModel):
    """Filter chapters by status string."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._status_filter: str = ""

    def set_status_filter(self, status: str) -> None:
        self._status_filter = status
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row: int, source_parent) -> bool:  # noqa: N802
        if not self._status_filter:
            return True
        model = self.sourceModel()
        idx = model.index(source_row, ChapterModel.COL_STATUS)
        status = model.data(idx, Qt.DisplayRole)
        return status == self._status_filter


class ChapterListWidget(QWidget):
    """Full chapter table with metrics, filtering, and sorting."""

    chapter_open_requested = Signal(int)  # chapter_number

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        bridge: AsyncBridge,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._session_factory = session_factory
        self._novel_id: int | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Filter row
        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Filter by status:"))

        self.status_combo = QComboBox()
        self.status_combo.addItem("All", "")
        for status in ["pending", "scraped", "translating", "translated", "review", "exported", "error", "skipped"]:
            self.status_combo.addItem(status.capitalize(), status)
        self.status_combo.currentIndexChanged.connect(self._on_status_filter)
        filter_row.addWidget(self.status_combo)

        self.count_label = QLabel("0 chapters")
        self.count_label.setObjectName("secondary")
        filter_row.addStretch(1)
        filter_row.addWidget(self.count_label)

        layout.addLayout(filter_row)

        # Table
        self.model = ChapterModel(session_factory, bridge, self)
        self.proxy = _StatusFilterProxy(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setSortRole(ChapterModel.SORT_ROLE)
        self.model.modelReset.connect(self._update_count)

        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSelectionBehavior(QTableView.SelectRows)
        self.table.setSelectionMode(QTableView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(ChapterModel.COL_NUMBER, Qt.AscendingOrder)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(
            ChapterModel.COL_TITLE, QHeaderView.Stretch
        )
        self.table.doubleClicked.connect(self._on_double_click)

        layout.addWidget(self.table, stretch=1)

    def set_dark_mode(self, is_dark: bool) -> None:
        self.model.set_dark_mode(is_dark)

    def set_novel(self, novel_id: int | None) -> None:
        self._novel_id = novel_id
        if novel_id is not None:
            asyncio.create_task(self._load(novel_id))
        else:
            self.model.clear()
            self._update_count()

    async def _load(self, novel_id: int) -> None:
        await self.model.refresh(novel_id)
        self._update_count()

    def _on_status_filter(self, _index: int) -> None:
        status = self.status_combo.currentData() or ""
        self.proxy.set_status_filter(status)
        self._update_count()

    def _on_double_click(self, proxy_index) -> None:
        source_index = self.proxy.mapToSource(proxy_index)
        chapter_num = self.model.chapter_number_at(source_index.row())
        if chapter_num is not None:
            self.chapter_open_requested.emit(chapter_num)

    def _update_count(self) -> None:
        visible = self.proxy.rowCount()
        total = self.model.rowCount()
        if visible == total:
            self.count_label.setText(f"{total} chapters")
        else:
            self.count_label.setText(f"{visible}/{total} chapters")
