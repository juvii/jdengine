"""Toast notification system for non-blocking user feedback.

Stacks up to 3 toasts in the bottom-right corner of the main window.
Each toast auto-dismisses after a severity-dependent timeout and fades
out with a QPropertyAnimation.
"""

from __future__ import annotations

import logging
from collections import deque

from PySide6.QtCore import QPropertyAnimation, QTimer, Qt, QEasingCurve, QPoint
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QWidget

logger = logging.getLogger(__name__)

# Severity → (timeout_ms, dark_bg, dark_fg, light_bg, light_fg, icon)
_SEVERITY_CONFIG = {
    "info":    (4000, "#1e1e1e", "#e0e0e0", "#f5f5f5", "#212121", "i"),
    "success": (3000, "#1b3a1b", "#4caf50", "#e8f5e9", "#1b5e20", "✓"),
    "warning": (5000, "#3a2e1b", "#ff9800", "#fff3e0", "#e65100", "!"),
    "error":   (8000, "#3a1b1b", "#f44336", "#ffebee", "#b71c1c", "✕"),
}

MAX_VISIBLE = 3
TOAST_WIDTH = 360
TOAST_HEIGHT = 48
TOAST_MARGIN = 12
TOAST_BOTTOM_OFFSET = 20
TOAST_RIGHT_OFFSET = 20
FADE_DURATION = 300


class _Toast(QFrame):
    """Single toast notification widget."""

    def __init__(
        self,
        message: str,
        severity: str,
        is_dark: bool,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setFixedSize(TOAST_WIDTH, TOAST_HEIGHT)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.Tool | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        self.setAttribute(Qt.WA_ShowWithoutActivating)

        config = _SEVERITY_CONFIG.get(severity, _SEVERITY_CONFIG["info"])
        timeout_ms, dark_bg, dark_fg, light_bg, light_fg, icon = config
        bg = dark_bg if is_dark else light_bg
        fg = dark_fg if is_dark else light_fg

        self.setStyleSheet(
            f"QFrame {{ background: {bg}; color: {fg}; border: 1px solid {fg}40; "
            f"border-radius: 8px; }}"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)

        icon_label = QLabel(icon)
        font = icon_label.font()
        font.setPixelSize(16)
        font.setWeight(QFont.Weight.Bold)
        icon_label.setFont(font)
        icon_label.setFixedWidth(20)
        icon_label.setAlignment(Qt.AlignCenter)
        icon_label.setStyleSheet(f"color: {fg}; background: transparent; border: none;")
        layout.addWidget(icon_label)

        msg_label = QLabel(message)
        msg_label.setWordWrap(True)
        msg_font = msg_label.font()
        msg_font.setPixelSize(12)
        msg_label.setFont(msg_font)
        msg_label.setStyleSheet(f"color: {fg}; background: transparent; border: none;")
        layout.addWidget(msg_label, stretch=1)

        self._timeout_ms = timeout_ms
        self._dismiss_timer = QTimer(self)
        self._dismiss_timer.setSingleShot(True)
        self._dismiss_timer.timeout.connect(self._start_fade_out)

    def show_toast(self) -> None:
        self.setWindowOpacity(1.0)
        self.show()
        self._dismiss_timer.start(self._timeout_ms)

    def _start_fade_out(self) -> None:
        self._fade = QPropertyAnimation(self, b"windowOpacity")
        self._fade.setDuration(FADE_DURATION)
        self._fade.setStartValue(1.0)
        self._fade.setEndValue(0.0)
        self._fade.setEasingCurve(QEasingCurve.OutCubic)
        self._fade.finished.connect(self._on_fade_done)
        self._fade.start()

    def _on_fade_done(self) -> None:
        self.close()
        self.deleteLater()

    def dismiss_now(self) -> None:
        self._dismiss_timer.stop()
        self.close()
        self.deleteLater()


class ToastManager:
    """Manages a stack of toast notifications anchored to a parent window."""

    def __init__(self, parent: QWidget, is_dark: bool = True):
        self._parent = parent
        self._is_dark = is_dark
        self._visible: deque[_Toast] = deque()
        self._queue: deque[tuple[str, str]] = deque()

    def set_dark_mode(self, is_dark: bool) -> None:
        self._is_dark = is_dark

    def show(self, message: str, severity: str = "info") -> None:
        """Show a toast or queue it if max visible reached."""
        if len(self._visible) >= MAX_VISIBLE:
            self._queue.append((message, severity))
            return
        self._create_and_show(message, severity)

    def info(self, message: str) -> None:
        self.show(message, "info")

    def success(self, message: str) -> None:
        self.show(message, "success")

    def warning(self, message: str) -> None:
        self.show(message, "warning")

    def error(self, message: str) -> None:
        self.show(message, "error")

    def _create_and_show(self, message: str, severity: str) -> None:
        toast = _Toast(message, severity, self._is_dark, self._parent)
        toast.destroyed.connect(lambda: self._on_toast_destroyed(toast))
        self._visible.append(toast)
        self._reposition()
        toast.show_toast()

    def _on_toast_destroyed(self, toast: _Toast) -> None:
        try:
            self._visible.remove(toast)
        except ValueError:
            pass
        self._reposition()

        # Show next queued toast
        if self._queue and len(self._visible) < MAX_VISIBLE:
            msg, sev = self._queue.popleft()
            self._create_and_show(msg, sev)

    def _reposition(self) -> None:
        """Stack visible toasts from bottom-right of parent."""
        parent_rect = self._parent.geometry()
        base_x = parent_rect.right() - TOAST_WIDTH - TOAST_RIGHT_OFFSET
        base_y = parent_rect.bottom() - TOAST_BOTTOM_OFFSET

        for i, toast in enumerate(reversed(list(self._visible))):
            y = base_y - (i + 1) * (TOAST_HEIGHT + TOAST_MARGIN)
            toast.move(QPoint(base_x, y))

    def dismiss_all(self) -> None:
        """Immediately dismiss all visible toasts."""
        self._queue.clear()
        for toast in list(self._visible):
            toast.dismiss_now()
        self._visible.clear()
