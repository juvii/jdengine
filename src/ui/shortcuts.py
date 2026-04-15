"""Keyboard shortcut manager for the JDEngine GUI.

Registers application-wide shortcuts on the main window and persists
user customizations via QSettings.  Shortcuts are identified by action
name so widgets can connect to them without knowing the key binding.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QWidget

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ShortcutBinding:
    """A named keyboard shortcut."""

    action: str
    default_key: str
    description: str


# Default key bindings — action name → (default key, description)
DEFAULT_BINDINGS: list[ShortcutBinding] = [
    ShortcutBinding("import",           "Ctrl+N",       "Import novel"),
    ShortcutBinding("save",             "Ctrl+S",       "Save edits"),
    ShortcutBinding("start_translate",  "Ctrl+T",       "Start / resume translation"),
    ShortcutBinding("pause_translate",  "Ctrl+P",       "Pause translation"),
    ShortcutBinding("export",           "Ctrl+E",       "Export novel"),
    ShortcutBinding("tab_1",            "Ctrl+1",       "Switch to Overview tab"),
    ShortcutBinding("tab_2",            "Ctrl+2",       "Switch to Chapters tab"),
    ShortcutBinding("tab_3",            "Ctrl+3",       "Switch to Reader tab"),
    ShortcutBinding("tab_4",            "Ctrl+4",       "Switch to Glossary tab"),
    ShortcutBinding("tab_5",            "Ctrl+5",       "Switch to Postprocess tab"),
    ShortcutBinding("tab_6",            "Ctrl+6",       "Switch to Sync tab"),
    ShortcutBinding("tab_7",            "Ctrl+7",       "Switch to Logs tab"),
    ShortcutBinding("prev_chapter",     "Ctrl+Left",    "Previous chapter"),
    ShortcutBinding("next_chapter",     "Ctrl+Right",   "Next chapter"),
    ShortcutBinding("refresh",          "F5",           "Refresh current view"),
    ShortcutBinding("settings",         "Ctrl+,",       "Open settings"),
    ShortcutBinding("toggle_theme",     "Ctrl+D",       "Toggle dark / light mode"),
    ShortcutBinding("focus_search",     "Ctrl+F",       "Focus search / filter"),
]


class ShortcutManager(QObject):
    """Registers and manages application keyboard shortcuts.

    Emits ``triggered(action_name)`` when any shortcut fires.
    Widgets can also connect to specific shortcuts via ``connect()``.
    """

    triggered = Signal(str)  # action name

    def __init__(self, parent_widget: QWidget, parent: QObject | None = None):
        super().__init__(parent or parent_widget)
        self._parent_widget = parent_widget
        self._settings = QSettings("JDEngine", "JDEngineTranslator")
        self._shortcuts: dict[str, QShortcut] = {}
        self._callbacks: dict[str, list] = {}

        self._register_defaults()

    def _register_defaults(self) -> None:
        for binding in DEFAULT_BINDINGS:
            saved_key = self._settings.value(
                f"shortcuts/{binding.action}", binding.default_key
            )
            self._register(binding.action, saved_key)

    def _register(self, action: str, key_str: str) -> None:
        seq = QKeySequence(key_str)
        shortcut = QShortcut(seq, self._parent_widget)
        shortcut.setContext(Qt.ApplicationShortcut)
        shortcut.activated.connect(lambda a=action: self._on_activated(a))
        self._shortcuts[action] = shortcut

    def _on_activated(self, action: str) -> None:
        self.triggered.emit(action)
        for cb in self._callbacks.get(action, []):
            try:
                cb()
            except Exception:
                logger.exception("Error in shortcut callback for %r", action)

    def connect(self, action: str, callback) -> None:
        """Connect a callback to a specific shortcut action."""
        self._callbacks.setdefault(action, []).append(callback)

    def disconnect(self, action: str, callback) -> None:
        """Remove a callback from a shortcut action."""
        cbs = self._callbacks.get(action, [])
        try:
            cbs.remove(callback)
        except ValueError:
            pass

    def rebind(self, action: str, key_str: str) -> None:
        """Change the key binding for an action and persist it."""
        old = self._shortcuts.pop(action, None)
        if old:
            old.setEnabled(False)
            old.deleteLater()

        self._register(action, key_str)
        self._settings.setValue(f"shortcuts/{action}", key_str)

    def reset_to_defaults(self) -> None:
        """Restore all shortcuts to their default bindings."""
        for shortcut in self._shortcuts.values():
            shortcut.setEnabled(False)
            shortcut.deleteLater()
        self._shortcuts.clear()

        self._settings.beginGroup("shortcuts")
        self._settings.remove("")
        self._settings.endGroup()

        self._register_defaults()

    def bindings(self) -> list[tuple[str, str, str]]:
        """Return list of (action, current_key, description) tuples."""
        result = []
        for binding in DEFAULT_BINDINGS:
            shortcut = self._shortcuts.get(binding.action)
            key = shortcut.key().toString() if shortcut else binding.default_key
            result.append((binding.action, key, binding.description))
        return result


# Need Qt import for shortcut context
from PySide6.QtCore import Qt  # noqa: E402
