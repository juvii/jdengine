"""Log viewer widget with level filtering, search, and auto-scroll.

Attaches a custom logging.Handler to the root logger to capture log
output in a ring buffer displayed in a read-only QTextEdit.
"""

from __future__ import annotations

import logging
from collections import deque

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

MAX_LINES = 10_000

# Level → (dark_color, light_color)
_LEVEL_COLORS = {
    "DEBUG":    ("#666666", "#9e9e9e"),
    "INFO":     ("#e0e0e0", "#212121"),
    "WARNING":  ("#ff9800", "#f57c00"),
    "ERROR":    ("#f44336", "#c62828"),
    "CRITICAL": ("#f44336", "#c62828"),
}


class _LogSignalEmitter(QObject):
    """Thread-safe bridge: logging handler → Qt signal."""
    log_received = Signal(str, str)  # formatted_message, level_name


class _QtLogHandler(logging.Handler):
    """Custom logging.Handler that emits Qt signals for each record."""

    def __init__(self, emitter: _LogSignalEmitter):
        super().__init__()
        self._emitter = emitter
        self.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        ))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._emitter.log_received.emit(msg, record.levelname)
        except Exception:
            self.handleError(record)


class LogViewerWidget(QWidget):
    """Read-only log viewer with level filtering and search."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._is_dark = True
        self._auto_scroll = True
        self._buffer: deque[tuple[str, str]] = deque(maxlen=MAX_LINES)
        self._level_filter: str = ""
        self._search_text: str = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # --- Filter row ---
        filter_row = QHBoxLayout()

        filter_row.addWidget(QLabel("Level:"))
        self.level_combo = QComboBox()
        self.level_combo.addItem("All", "")
        for level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            self.level_combo.addItem(level, level)
        self.level_combo.currentIndexChanged.connect(self._on_filter_change)
        filter_row.addWidget(self.level_combo)

        filter_row.addWidget(QLabel("Search:"))
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("filter log text...")
        self.search_edit.textChanged.connect(self._on_search_change)
        filter_row.addWidget(self.search_edit, stretch=1)

        self.auto_scroll_cb = QCheckBox("Auto-scroll")
        self.auto_scroll_cb.setChecked(True)
        self.auto_scroll_cb.toggled.connect(self._on_auto_scroll_toggle)
        filter_row.addWidget(self.auto_scroll_cb)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self._clear)
        filter_row.addWidget(self.clear_btn)

        self.count_label = QLabel("0 lines")
        self.count_label.setObjectName("secondary")
        filter_row.addWidget(self.count_label)

        layout.addLayout(filter_row)

        # --- Log text area ---
        self.text_edit = QTextEdit()
        self.text_edit.setReadOnly(True)
        self.text_edit.setLineWrapMode(QTextEdit.NoWrap)
        font = QFont("Cascadia Code", 11)
        font.setStyleHint(QFont.Monospace)
        self.text_edit.setFont(font)
        layout.addWidget(self.text_edit, stretch=1)

        # Detect manual scrolling
        self.text_edit.verticalScrollBar().valueChanged.connect(self._on_scroll)

        # --- Set up log handler ---
        self._emitter = _LogSignalEmitter(self)
        self._handler = _QtLogHandler(self._emitter)
        self._handler.setLevel(logging.DEBUG)
        self._emitter.log_received.connect(self._on_log_received)

    def attach_to_root_logger(self) -> None:
        """Attach the handler to the root logger."""
        logging.getLogger().addHandler(self._handler)

    def detach_from_root_logger(self) -> None:
        """Remove the handler from the root logger."""
        logging.getLogger().removeHandler(self._handler)

    def set_dark_mode(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        self._rebuild_display()

    def _on_log_received(self, message: str, level: str) -> None:
        self._buffer.append((message, level))

        # Check filters
        if self._level_filter and level != self._level_filter:
            self._update_count()
            return
        if self._search_text and self._search_text.lower() not in message.lower():
            self._update_count()
            return

        self._append_line(message, level)
        self._update_count()

    def _append_line(self, message: str, level: str) -> None:
        color_pair = _LEVEL_COLORS.get(level, _LEVEL_COLORS["INFO"])
        color = color_pair[0] if self._is_dark else color_pair[1]

        cursor = self.text_edit.textCursor()
        cursor.movePosition(QTextCursor.End)

        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        cursor.insertText(message + "\n", fmt)

        if self._auto_scroll:
            self.text_edit.setTextCursor(cursor)
            self.text_edit.ensureCursorVisible()

    def _on_filter_change(self, _index: int) -> None:
        self._level_filter = self.level_combo.currentData() or ""
        self._rebuild_display()

    def _on_search_change(self, text: str) -> None:
        self._search_text = text
        self._rebuild_display()

    def _on_auto_scroll_toggle(self, checked: bool) -> None:
        self._auto_scroll = checked
        if checked:
            cursor = self.text_edit.textCursor()
            cursor.movePosition(QTextCursor.End)
            self.text_edit.setTextCursor(cursor)
            self.text_edit.ensureCursorVisible()

    def _on_scroll(self, value: int) -> None:
        sb = self.text_edit.verticalScrollBar()
        # If user scrolled away from bottom, pause auto-scroll
        if value < sb.maximum() - 5:
            if self._auto_scroll:
                self._auto_scroll = False
                self.auto_scroll_cb.blockSignals(True)
                self.auto_scroll_cb.setChecked(False)
                self.auto_scroll_cb.blockSignals(False)
        elif not self._auto_scroll and value >= sb.maximum() - 5:
            self._auto_scroll = True
            self.auto_scroll_cb.blockSignals(True)
            self.auto_scroll_cb.setChecked(True)
            self.auto_scroll_cb.blockSignals(False)

    def _rebuild_display(self) -> None:
        """Rebuild the text display from the buffer with current filters."""
        self.text_edit.clear()
        search_lower = self._search_text.lower()

        for message, level in self._buffer:
            if self._level_filter and level != self._level_filter:
                continue
            if search_lower and search_lower not in message.lower():
                continue
            self._append_line(message, level)

        self._update_count()

    def _update_count(self) -> None:
        total = len(self._buffer)
        displayed = self.text_edit.document().blockCount() - 1  # -1 for trailing empty block
        if displayed == total:
            self.count_label.setText(f"{total} lines")
        else:
            self.count_label.setText(f"{displayed}/{total} lines")

    def _clear(self) -> None:
        self._buffer.clear()
        self.text_edit.clear()
        self._update_count()
