"""Translation history viewer dialog for a single chapter."""

from __future__ import annotations

import asyncio
import difflib
from datetime import timezone

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import Chapter, TranslationHistory


class HistoryDialog(QDialog):
    """Shows translation history entries for a chapter with diff view."""

    restored = Signal(int)  # chapter_id after restore

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        chapter_id: int,
        chapter_number: int,
        parent=None,
    ):
        super().__init__(parent)
        self._session_factory = session_factory
        self._chapter_id = chapter_id
        self._entries: list[TranslationHistory] = []
        self._current_text: str = ""

        self.setWindowTitle(f"Translation History \u2014 Chapter {chapter_number}")
        self.resize(900, 600)

        layout = QVBoxLayout(self)

        splitter = QSplitter(Qt.Vertical, self)
        layout.addWidget(splitter, stretch=1)

        # -- Top: version table --
        top_layout = QVBoxLayout()
        top_widget = QWidget()
        top_widget.setLayout(top_layout)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Version", "Model", "Tokens In", "Tokens Out", "Date"]
        )
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.currentCellChanged.connect(self._on_row_changed)
        top_layout.addWidget(self.table)
        splitter.addWidget(top_widget)

        # -- Bottom: diff view --
        bottom_layout = QVBoxLayout()
        bottom_widget = QWidget()
        bottom_widget.setLayout(bottom_layout)

        diff_header = QHBoxLayout()
        self.diff_label = QLabel("Select a version to compare against current translation")
        diff_header.addWidget(self.diff_label)
        diff_header.addStretch(1)

        self.restore_btn = QPushButton("Restore This Version")
        self.restore_btn.setEnabled(False)
        self.restore_btn.clicked.connect(self._restore_selected)
        diff_header.addWidget(self.restore_btn)
        bottom_layout.addLayout(diff_header)

        self.diff_view = QTextEdit()
        self.diff_view.setReadOnly(True)
        self.diff_view.setFont(QFont("monospace", 10))
        bottom_layout.addWidget(self.diff_view)
        splitter.addWidget(bottom_widget)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)

        # Close button
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

    async def load(self) -> None:
        """Load history entries and current chapter text from DB."""
        async with self._session_factory() as session:
            chapter = await session.get(Chapter, self._chapter_id)
            if chapter:
                self._current_text = chapter.translated_content or ""

            result = await session.execute(
                select(TranslationHistory)
                .where(TranslationHistory.chapter_id == self._chapter_id)
                .order_by(TranslationHistory.version.desc())
            )
            self._entries = list(result.scalars().all())

        self.table.setRowCount(len(self._entries))
        for i, entry in enumerate(self._entries):
            self.table.setItem(i, 0, _num_item(entry.version))
            self.table.setItem(i, 1, QTableWidgetItem(entry.translator_model or "\u2014"))
            self.table.setItem(i, 2, _num_item(entry.tokens_input))
            self.table.setItem(i, 3, _num_item(entry.tokens_output))
            ts = entry.created_at
            if ts and ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            date_str = ts.strftime("%Y-%m-%d %H:%M") if ts else "\u2014"
            self.table.setItem(i, 4, QTableWidgetItem(date_str))

        if not self._entries:
            self.diff_label.setText("No history entries found for this chapter")

    def _on_row_changed(self, row: int, _col: int, _prev_row: int, _prev_col: int) -> None:
        if row < 0 or row >= len(self._entries):
            self.restore_btn.setEnabled(False)
            return

        self.restore_btn.setEnabled(True)
        entry = self._entries[row]
        self.diff_label.setText(f"Diff: v{entry.version} \u2192 current")
        self._show_diff(entry.translated_content, self._current_text)

    def _show_diff(self, old_text: str, new_text: str) -> None:
        """Render a unified diff with color-coded insertions/deletions."""
        old_lines = old_text.splitlines(keepends=True)
        new_lines = new_text.splitlines(keepends=True)

        diff = list(difflib.unified_diff(old_lines, new_lines, n=3))

        self.diff_view.clear()
        cursor = self.diff_view.textCursor()

        fmt_add = QTextCharFormat()
        fmt_add.setForeground(QColor("#50fa7b"))
        fmt_add.setBackground(QColor("#1a3a1a"))

        fmt_del = QTextCharFormat()
        fmt_del.setForeground(QColor("#ff5555"))
        fmt_del.setBackground(QColor("#3a1a1a"))

        fmt_hunk = QTextCharFormat()
        fmt_hunk.setForeground(QColor("#8be9fd"))

        fmt_default = QTextCharFormat()

        if not diff:
            cursor.insertText(
                "No differences \u2014 version matches current translation.\n",
                fmt_default,
            )
            return

        for line in diff:
            if line.startswith("+++") or line.startswith("---"):
                continue
            elif line.startswith("@@"):
                cursor.insertText(line, fmt_hunk)
            elif line.startswith("+"):
                cursor.insertText(line, fmt_add)
            elif line.startswith("-"):
                cursor.insertText(line, fmt_del)
            else:
                cursor.insertText(line, fmt_default)

        self.diff_view.moveCursor(QTextCursor.Start)

    def _restore_selected(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self._entries):
            return

        entry = self._entries[row]
        confirm = QMessageBox.question(
            self,
            "Restore Version",
            f"Replace current translation with version {entry.version}?\n"
            "The current text will be saved as a new history entry.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return

        asyncio.create_task(self._do_restore(entry))

    async def _do_restore(self, entry: TranslationHistory) -> None:
        """Restore a historical version, saving current as new history."""
        async with self._session_factory() as session:
            chapter = await session.get(Chapter, self._chapter_id)
            if not chapter:
                return

            # Save current as new history entry
            max_ver = await session.execute(
                select(func.max(TranslationHistory.version))
                .where(TranslationHistory.chapter_id == self._chapter_id)
            )
            next_version = (max_ver.scalar() or 0) + 1

            history = TranslationHistory(
                chapter_id=self._chapter_id,
                version=next_version,
                translated_content=chapter.translated_content or "",
                summary=chapter.summary or "",
                translator_model=chapter.translation_model or "",
                tokens_input=chapter.token_count_source,
                tokens_output=chapter.token_count_target,
            )
            session.add(history)

            # Restore selected version
            chapter.translated_content = entry.translated_content
            await session.commit()

        self._current_text = entry.translated_content
        self.restored.emit(self._chapter_id)
        await self.load()  # Refresh table


def _num_item(value) -> QTableWidgetItem:
    """Create a right-aligned numeric table item."""
    item = QTableWidgetItem(str(value) if value else "0")
    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return item
