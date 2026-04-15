"""Left sidebar with persistent novel list, import button, and quick stats.

The sidebar drives novel selection through AppState so all content tabs
stay synchronized without maintaining their own novel combo boxes.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.ui.state import AppState, NovelInfo
from src.ui.widgets.base import StatusDot

logger = logging.getLogger(__name__)


# Novel status → palette attribute for the status dot
_STATUS_DOT_MAP = {
    "pending":     "status_idle",
    "ingesting":   "status_running",
    "translating": "status_running",
    "paused":      "status_paused",
    "complete":    "status_complete",
}


class _NovelItemWidget(QWidget):
    """Custom widget rendered inside each QListWidgetItem."""

    def __init__(self, info: NovelInfo, parent: QWidget | None = None):
        super().__init__(parent)
        self.novel_id = info.novel_id
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setStyleSheet("background: transparent;")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(8)

        # Status dot
        self.dot = StatusDot(size=8, parent=self)
        layout.addWidget(self.dot)

        # Text block
        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(1)

        self.title_label = QLabel(info.title)
        self.title_label.setStyleSheet("background: transparent; border: none;")
        font = self.title_label.font()
        font.setPixelSize(13)
        font.setWeight(QFont.Weight.Medium)
        self.title_label.setFont(font)

        self.meta_label = QLabel()
        self.meta_label.setObjectName("secondary")
        self.meta_label.setStyleSheet("background: transparent; border: none;")
        meta_font = self.meta_label.font()
        meta_font.setPixelSize(11)
        self.meta_label.setFont(meta_font)

        text_layout.addWidget(self.title_label)
        text_layout.addWidget(self.meta_label)
        layout.addLayout(text_layout, stretch=1)

    def sizeHint(self) -> QSize:  # noqa: N802
        # Ensure enough vertical space for title + meta label + padding
        return QSize(200, 48)

    def update_info(self, info: NovelInfo, palette) -> None:
        self.title_label.setText(info.title)
        progress = f"{info.translated}/{info.total}"
        cost = f"${info.cost_usd:.4f}" if info.cost_usd > 0 else ""
        parts = [progress]
        if cost:
            parts.append(cost)
        self.meta_label.setText(" · ".join(parts))

        dot_attr = _STATUS_DOT_MAP.get(info.status, "status_idle")
        self.dot.set_color(getattr(palette, dot_attr, "#555555"))


class NovelSidebar(QWidget):
    """Persistent novel list sidebar driving AppState selection."""

    import_requested = Signal()
    theme_toggle_requested = Signal()

    def __init__(self, app_state: AppState, parent: QWidget | None = None):
        super().__init__(parent)
        self._state = app_state
        self._palette = None  # Set by main window after theme init

        self.setMinimumWidth(220)
        self.setMaximumWidth(360)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # Header
        header = QHBoxLayout()
        header_label = QLabel("Novels")
        header_label.setObjectName("heading")
        font = header_label.font()
        font.setPixelSize(15)
        font.setWeight(QFont.Weight.DemiBold)
        header_label.setFont(font)
        header.addWidget(header_label)
        header.addStretch(1)

        self.import_btn = QPushButton("+ Import")
        self.import_btn.setObjectName("primary")
        self.import_btn.setFixedHeight(28)
        self.import_btn.clicked.connect(self.import_requested.emit)
        header.addWidget(self.import_btn)
        layout.addLayout(header)

        # Novel list
        self.novel_list = QListWidget()
        self.novel_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.novel_list.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.novel_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.novel_list.currentRowChanged.connect(self._on_row_changed)
        layout.addWidget(self.novel_list, stretch=1)

        # Quick stats for selected novel
        self.stats_label = QLabel()
        self.stats_label.setObjectName("secondary")
        self.stats_label.setWordWrap(True)
        stats_font = self.stats_label.font()
        stats_font.setPixelSize(11)
        self.stats_label.setFont(stats_font)
        layout.addWidget(self.stats_label)

        # Theme toggle
        bottom_row = QHBoxLayout()
        self.theme_btn = QPushButton("Toggle Theme")
        self.theme_btn.setFixedHeight(28)
        self.theme_btn.clicked.connect(self.theme_toggle_requested.emit)
        bottom_row.addStretch(1)
        bottom_row.addWidget(self.theme_btn)
        layout.addLayout(bottom_row)

        # Subscribe to state changes
        app_state.novel_list_refreshed.connect(self._rebuild_list)
        app_state.pipeline_state_changed.connect(self._on_pipeline_state)

    def set_palette(self, palette) -> None:
        """Update palette reference for status dot colors."""
        self._palette = palette
        self._rebuild_list()

    def _rebuild_list(self) -> None:
        """Rebuild the QListWidget from AppState novel cache."""
        current_id = self._state.current_novel_id
        self.novel_list.blockSignals(True)
        self.novel_list.clear()

        select_row = -1
        for i, info in enumerate(self._state.novels):
            item = QListWidgetItem(self.novel_list)
            item.setData(Qt.UserRole, info.novel_id)
            widget = _NovelItemWidget(info)
            if self._palette:
                widget.update_info(info, self._palette)
            item.setSizeHint(widget.sizeHint())
            self.novel_list.setItemWidget(item, widget)
            if info.novel_id == current_id:
                select_row = i

        self.novel_list.blockSignals(False)

        if select_row >= 0:
            self.novel_list.setCurrentRow(select_row)
        self._update_stats()

    def _on_row_changed(self, row: int) -> None:
        if row < 0:
            return
        item = self.novel_list.item(row)
        if item is None:
            return
        novel_id = item.data(Qt.UserRole)
        if novel_id is not None:
            self._state.select_novel(novel_id)
            self._update_stats()

    def _on_pipeline_state(self, novel_id: int, is_running: bool) -> None:
        # Refresh dots to show running/paused state
        self._rebuild_list()

    def _update_stats(self) -> None:
        info = self._state.novel_info(self._state.current_novel_id) if self._state.current_novel_id else None
        if info is None:
            self.stats_label.setText("")
            return

        parts = [
            f"Status: {info.status}",
            f"Progress: {info.translated}/{info.total}",
        ]
        if info.cost_usd > 0:
            parts.append(f"Cost: ${info.cost_usd:.4f}")
        self.stats_label.setText("\n".join(parts))

    def select_novel_by_id(self, novel_id: int) -> None:
        """Programmatically select a novel in the list."""
        for i in range(self.novel_list.count()):
            item = self.novel_list.item(i)
            if item and item.data(Qt.UserRole) == novel_id:
                self.novel_list.setCurrentRow(i)
                return
