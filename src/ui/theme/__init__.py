"""Theme engine for JDEngine GUI.

Manages QSS loading, runtime dark/light switching, and palette access.
Persists user preference via QSettings.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtWidgets import QApplication

from src.ui.theme.palette import DARK, LIGHT, Palette

logger = logging.getLogger(__name__)

_QSS_DIR = Path(__file__).parent


class ThemeManager(QObject):
    """Loads and applies QSS themes with runtime switching."""

    theme_changed = Signal(str)  # "dark" or "light"

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._settings = QSettings("JDEngine", "JDEngineTranslator")
        self._current: str = self._settings.value("theme/mode", "dark")
        self._palette: Palette = DARK if self._current == "dark" else LIGHT

    @property
    def mode(self) -> str:
        return self._current

    @property
    def palette(self) -> Palette:
        return self._palette

    @property
    def is_dark(self) -> bool:
        return self._current == "dark"

    def apply(self, app: QApplication | None = None) -> None:
        """Apply the current theme to the application."""
        app = app or QApplication.instance()
        if app is None:
            return

        qss = self._load_qss()
        app.setStyleSheet(qss)
        logger.debug("Applied %s theme (%d chars QSS)", self._current, len(qss))

    def toggle(self) -> None:
        """Switch between dark and light themes."""
        new_mode = "light" if self._current == "dark" else "dark"
        self.set_mode(new_mode)

    def set_mode(self, mode: str) -> None:
        """Set theme to 'dark' or 'light' and apply."""
        if mode not in ("dark", "light"):
            return
        self._current = mode
        self._palette = DARK if mode == "dark" else LIGHT
        self._settings.setValue("theme/mode", mode)
        self.apply()
        self.theme_changed.emit(mode)

    def _load_qss(self) -> str:
        """Load and interpolate the QSS file for the current theme."""
        qss_file = _QSS_DIR / f"{self._current}.qss"
        if not qss_file.exists():
            logger.warning("QSS file not found: %s", qss_file)
            return ""

        template = qss_file.read_text(encoding="utf-8")
        p = self._palette

        replacements = {
            "@surface_alt": p.surface_alt,
            "@surface": p.surface,
            "@base": p.base,
            "@overlay": p.overlay,
            "@text_secondary": p.text_secondary,
            "@text_disabled": p.text_disabled,
            "@text": p.text,
            "@border_focus": p.border_focus,
            "@border": p.border,
            "@accent_hover": p.accent_hover,
            "@accent": p.accent,
            "@success": p.success,
            "@warning": p.warning,
            "@error": p.error,
            "@info": p.info,
        }

        result = template
        # Replace longest tokens first to avoid partial matches
        for token in sorted(replacements, key=len, reverse=True):
            result = result.replace(token, replacements[token])

        return result
