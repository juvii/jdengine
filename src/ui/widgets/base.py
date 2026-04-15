"""Reusable styled widget building blocks for consistent UI.

All widgets here use objectName-based QSS selectors so they pick up
theme colors automatically from the active stylesheet.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class StyledCard(QFrame):
    """Rounded card container with optional title.

    Uses objectName="card" for QSS styling.
    """

    def __init__(self, title: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setFrameShape(QFrame.StyledPanel)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(16, 12, 16, 12)
        self._layout.setSpacing(8)

        self._title_label: QLabel | None = None
        if title:
            self._title_label = QLabel(title)
            self._title_label.setObjectName("heading")
            font = self._title_label.font()
            font.setWeight(QFont.Weight.DemiBold)
            self._title_label.setFont(font)
            self._layout.addWidget(self._title_label)

        self._content_layout = QVBoxLayout()
        self._content_layout.setContentsMargins(0, 0, 0, 0)
        self._content_layout.setSpacing(4)
        self._layout.addLayout(self._content_layout)

    @property
    def content_layout(self) -> QVBoxLayout:
        """Layout for adding child widgets."""
        return self._content_layout

    def set_title(self, text: str) -> None:
        if self._title_label:
            self._title_label.setText(text)


class StatusBadge(QLabel):
    """Small colored pill showing a status string.

    Call set_status() with one of: idle, running, paused, complete, error,
    success, warning, info.  The badge picks up the appropriate color from
    inline stylesheet using the semantic palette.
    """

    _STATUS_STYLES = {
        "idle":     ("background: #555555; color: #e0e0e0;", "background: #bdbdbd; color: #212121;"),
        "running":  ("background: #4a9eff; color: #121212;", "background: #1976d2; color: #ffffff;"),
        "paused":   ("background: #ff9800; color: #121212;", "background: #f57c00; color: #ffffff;"),
        "complete": ("background: #4caf50; color: #121212;", "background: #2e7d32; color: #ffffff;"),
        "error":    ("background: #f44336; color: #121212;", "background: #c62828; color: #ffffff;"),
        "success":  ("background: #4caf50; color: #121212;", "background: #2e7d32; color: #ffffff;"),
        "warning":  ("background: #ff9800; color: #121212;", "background: #f57c00; color: #ffffff;"),
        "info":     ("background: #29b6f6; color: #121212;", "background: #0288d1; color: #ffffff;"),
    }

    def __init__(self, text: str = "", status: str = "idle", parent: QWidget | None = None):
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignCenter)
        self._is_dark = True  # default; ThemeManager can update
        self.set_status(status)

    def set_dark_mode(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        # Re-apply current status to pick up new color
        self.set_status(self._current_status)

    def set_status(self, status: str) -> None:
        self._current_status = status
        dark_style, light_style = self._STATUS_STYLES.get(status, self._STATUS_STYLES["idle"])
        base = dark_style if self._is_dark else light_style
        self.setStyleSheet(
            f"{base} border-radius: 8px; padding: 2px 10px; font-size: 11px; font-weight: 600;"
        )


class MetricDisplay(QWidget):
    """Compact metric readout: label above, large value below, optional delta."""

    def __init__(
        self,
        label: str = "",
        value: str = "—",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self._label = QLabel(label)
        self._label.setObjectName("secondary")
        font = self._label.font()
        font.setPixelSize(11)
        self._label.setFont(font)

        self._value = QLabel(value)
        font_v = self._value.font()
        font_v.setPixelSize(20)
        font_v.setWeight(QFont.Weight.DemiBold)
        self._value.setFont(font_v)

        self._delta = QLabel()
        self._delta.setObjectName("secondary")
        self._delta.setVisible(False)
        font_d = self._delta.font()
        font_d.setPixelSize(11)
        self._delta.setFont(font_d)

        layout.addWidget(self._label)
        layout.addWidget(self._value)
        layout.addWidget(self._delta)

    def set_label(self, text: str) -> None:
        self._label.setText(text)

    def set_value(self, text: str) -> None:
        self._value.setText(text)

    def set_delta(self, text: str, positive: bool = True) -> None:
        self._delta.setText(text)
        self._delta.setVisible(bool(text))
        color = "#4caf50" if positive else "#f44336"
        self._delta.setStyleSheet(f"color: {color};")


class CollapsibleSection(QWidget):
    """Header bar that toggles visibility of child content."""

    toggled = Signal(bool)  # True = expanded

    def __init__(self, title: str = "", expanded: bool = True, parent: QWidget | None = None):
        super().__init__(parent)
        self._expanded = expanded

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Header row
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)

        self._arrow = QLabel("▼" if expanded else "▶")
        self._arrow.setFixedWidth(16)
        self._arrow.setAlignment(Qt.AlignCenter)
        self._arrow.setStyleSheet("font-size: 10px;")

        self._title = QLabel(title)
        self._title.setObjectName("heading")
        font = self._title.font()
        font.setWeight(QFont.Weight.DemiBold)
        font.setPixelSize(13)
        self._title.setFont(font)

        self._toggle_btn = QPushButton()
        self._toggle_btn.setFlat(True)
        self._toggle_btn.setFixedSize(QSize(20, 20))
        self._toggle_btn.setCursor(Qt.PointingHandCursor)
        self._toggle_btn.clicked.connect(self.toggle)
        self._toggle_btn.setStyleSheet("border: none; background: transparent;")

        header.addWidget(self._arrow)
        header.addWidget(self._title, stretch=1)

        header_widget = QWidget()
        header_widget.setLayout(header)
        header_widget.setCursor(Qt.PointingHandCursor)
        header_widget.mousePressEvent = lambda _: self.toggle()

        outer.addWidget(header_widget)

        # Content area
        self._content = QWidget()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(0, 4, 0, 0)
        self._content_layout.setSpacing(4)
        self._content.setVisible(expanded)
        outer.addWidget(self._content)

    @property
    def content_layout(self) -> QVBoxLayout:
        return self._content_layout

    @property
    def expanded(self) -> bool:
        return self._expanded

    def toggle(self) -> None:
        self._expanded = not self._expanded
        self._content.setVisible(self._expanded)
        self._arrow.setText("▼" if self._expanded else "▶")
        self.toggled.emit(self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        if expanded != self._expanded:
            self.toggle()

    def set_title(self, text: str) -> None:
        self._title.setText(text)


class StatusDot(QWidget):
    """Tiny colored circle for inline status indication."""

    def __init__(self, color: str = "#555555", size: int = 10, parent: QWidget | None = None):
        super().__init__(parent)
        self._color = QColor(color)
        self._size = size
        self.setFixedSize(QSize(size, size))
        self.setAttribute(Qt.WA_TranslucentBackground)

    def set_color(self, color: str) -> None:
        self._color = QColor(color)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(self._color)
        painter.drawEllipse(0, 0, self._size, self._size)
