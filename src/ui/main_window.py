"""Main GUI window with sidebar navigation and tabbed content area.

Replaces the flat QTabWidget layout with a persistent novel sidebar on
the left and a tab bar for content on the right.  Novel selection flows
through AppState so all tabs stay synchronized.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QMainWindow,
    QMenu,
    QMessageBox,
    QSplitter,
    QTabWidget,
)
from qasync import asyncClose
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.config import JDEngineConfig
from src.core.database import close_db
from src.ui.bridge import AsyncBridge
from src.ui.shortcuts import ShortcutManager
from src.ui.state import AppState
from src.ui.theme import ThemeManager
from src.ui.dialogs.settings_dialog import SettingsDialog
from src.ui.widgets.chapter_list import ChapterListWidget
from src.ui.widgets.chapter_view import ChapterViewWidget
from src.ui.widgets.dashboard import DashboardWidget
from src.ui.widgets.glossary_editor import GlossaryEditorWidget
from src.ui.widgets.log_viewer import LogViewerWidget
from src.ui.widgets.postprocess import PostprocessWidget
from src.ui.widgets.sidebar import NovelSidebar
from src.ui.widgets.sync import SyncWidget
from src.ui.widgets.toast import ToastManager

logger = logging.getLogger(__name__)

_SETTINGS_ORG = "JDEngine"
_SETTINGS_APP = "JDEngineTranslator"


class JDEngineMainWindow(QMainWindow):
    """Top-level application window with sidebar + tabbed content."""

    def __init__(
        self,
        config: JDEngineConfig,
        session_factory: async_sessionmaker[AsyncSession],
        bridge: AsyncBridge,
        theme: ThemeManager,
        parent=None,
    ):
        super().__init__(parent)
        self._bridge = bridge
        self._config = config
        self._theme = theme
        self._session_factory = session_factory
        self._settings = QSettings(_SETTINGS_ORG, _SETTINGS_APP)

        self.setWindowTitle("JDEngine Translator")
        self.resize(1400, 900)

        # --- Centralized state ---
        self.app_state = AppState(session_factory, parent=self)

        # --- Shortcuts ---
        self.shortcuts = ShortcutManager(self)

        # --- Toast notifications ---
        self.toasts = ToastManager(self, is_dark=theme.is_dark)

        # --- Layout: splitter with sidebar + tabs ---
        self.splitter = QSplitter(Qt.Horizontal, self)
        self.setCentralWidget(self.splitter)

        # Left: sidebar
        self.sidebar = NovelSidebar(self.app_state, self)
        self.sidebar.set_palette(theme.palette)
        self.splitter.addWidget(self.sidebar)

        # Right: tabbed content
        self.tabs = QTabWidget(self)
        self.splitter.addWidget(self.tabs)

        # Splitter proportions: sidebar ~260px, rest to content
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([260, 1140])

        # --- Content tabs ---
        self.dashboard = DashboardWidget(config, session_factory, bridge, self)
        self.chapter_list = ChapterListWidget(session_factory, bridge, self)
        self.glossary_editor = GlossaryEditorWidget(session_factory, bridge, self)
        self.chapter_view = ChapterViewWidget(session_factory, bridge, self)
        self.postprocess = PostprocessWidget(config, session_factory, bridge, self)

        self.sync_widget = SyncWidget(session_factory, bridge, self)

        self.log_viewer = LogViewerWidget(self)
        self.log_viewer.attach_to_root_logger()

        self.tabs.addTab(self.dashboard, "Overview")
        self.tabs.addTab(self.chapter_list, "Chapters")
        self.tabs.addTab(self.chapter_view, "Reader")
        self.tabs.addTab(self.glossary_editor, "Glossary")
        self.tabs.addTab(self.postprocess, "Postprocess")
        self.tabs.addTab(self.sync_widget, "Sync")
        self.tabs.addTab(self.log_viewer, "Logs")

        # --- Menu bar ---
        self._build_menu_bar()

        # --- Wire AppState → existing widget set_novel() ---
        self.app_state.novel_changed.connect(self._on_novel_changed)

        # --- Wire sidebar signals ---
        self.sidebar.import_requested.connect(self.dashboard._open_import_dialog)
        self.sidebar.theme_toggle_requested.connect(self._toggle_theme)

        # --- Wire dashboard cross-tab signals (preserve existing behavior) ---
        self.dashboard.novel_selected.connect(self._on_dashboard_novel_selected)
        self.dashboard.postprocess_requested.connect(self._on_postprocess_requested)
        self.dashboard.postprocess_prepare_requested.connect(self._on_postprocess_prepare_requested)
        self.postprocess.open_chapter_requested.connect(self._on_postprocess_open_chapter)

        # --- Wire chapter list double-click → open in Reader ---
        self.chapter_list.chapter_open_requested.connect(self._on_chapter_list_open)

        # --- Wire bridge → toasts ---
        bridge.pipeline_complete.connect(self._toast_pipeline_complete)
        bridge.pipeline_error.connect(self._toast_pipeline_error)
        bridge.pipeline_paused.connect(self._toast_pipeline_paused)

        # --- Wire keyboard shortcuts ---
        self.shortcuts.connect("tab_1", lambda: self.tabs.setCurrentIndex(0))
        self.shortcuts.connect("tab_2", lambda: self.tabs.setCurrentIndex(1))
        self.shortcuts.connect("tab_3", lambda: self.tabs.setCurrentIndex(2))
        self.shortcuts.connect("tab_4", lambda: self.tabs.setCurrentIndex(3))
        self.shortcuts.connect("tab_5", lambda: self.tabs.setCurrentIndex(4))
        self.shortcuts.connect("tab_6", lambda: self.tabs.setCurrentIndex(5))
        self.shortcuts.connect("tab_7", lambda: self.tabs.setCurrentIndex(6))
        self.shortcuts.connect("import", self.dashboard._open_import_dialog)
        self.shortcuts.connect("toggle_theme", self._toggle_theme)
        self.shortcuts.connect("start_translate", lambda: self.dashboard.start_selected())
        self.shortcuts.connect("pause_translate", lambda: self.dashboard.pause_selected())
        self.shortcuts.connect("export", lambda: self.dashboard.export_selected())
        self.shortcuts.connect("save", lambda: self.chapter_view.save_edits() if hasattr(self.chapter_view, 'save_edits') else None)
        self.shortcuts.connect("refresh", self._refresh_current)
        self.shortcuts.connect("settings", self._open_settings)

        # --- Wire theme changes ---
        theme.theme_changed.connect(self._on_theme_changed)

        # --- Restore saved state ---
        self._restore_state()

        # --- Initial data load ---
        self.app_state.schedule_refresh()

    # -- Menu bar --

    def _build_menu_bar(self) -> None:
        menu_bar = self.menuBar()

        # File menu
        file_menu = menu_bar.addMenu("&File")
        self._add_action(file_menu, "&Import Novel...", self.dashboard._open_import_dialog, QKeySequence("Ctrl+N"))
        self._add_action(file_menu, "&Export...", lambda: self.dashboard.export_selected(), QKeySequence("Ctrl+E"))
        file_menu.addSeparator()
        self._add_action(file_menu, "&Settings...", self._open_settings, QKeySequence("Ctrl+,"))
        file_menu.addSeparator()
        self._add_action(file_menu, "E&xit", self.close, QKeySequence("Ctrl+Q"))

        # Novel menu
        novel_menu = menu_bar.addMenu("&Novel")
        self._add_action(novel_menu, "&Start Translation", lambda: self.dashboard.start_selected(), QKeySequence("Ctrl+T"))
        self._add_action(novel_menu, "&Pause Translation", lambda: self.dashboard.pause_selected(), QKeySequence("Ctrl+P"))
        self._add_action(novel_menu, "&Resume Translation", lambda: self.dashboard.resume_selected())
        novel_menu.addSeparator()
        self._add_action(novel_menu, "Extract &Glossary", lambda: self.glossary_editor.run_extract())
        self._add_action(novel_menu, "&Mature Glossary", lambda: self.glossary_editor.run_mature())

        # View menu
        view_menu = menu_bar.addMenu("&View")
        tab_names = ["&Overview", "&Chapters", "&Reader", "&Glossary", "P&ostprocess", "&Sync", "&Logs"]
        for i, name in enumerate(tab_names):
            shortcut = QKeySequence(f"Ctrl+{i + 1}") if i < 7 else None
            self._add_action(view_menu, name, lambda idx=i: self.tabs.setCurrentIndex(idx), shortcut)
        view_menu.addSeparator()
        self._add_action(view_menu, "Toggle &Dark Mode", self._toggle_theme, QKeySequence("Ctrl+D"))
        self._add_action(view_menu, "Re&fresh", self._refresh_current, QKeySequence("F5"))

        # Help menu
        help_menu = menu_bar.addMenu("&Help")
        self._add_action(help_menu, "&Keyboard Shortcuts", self._show_shortcuts_help)
        self._add_action(help_menu, "&About JDEngine", self._show_about)

    @staticmethod
    def _add_action(menu: QMenu, text: str, callback, shortcut: QKeySequence | None = None) -> QAction:
        action = menu.addAction(text)
        action.triggered.connect(callback)
        if shortcut:
            action.setShortcut(shortcut)
        return action

    def _show_shortcuts_help(self) -> None:
        entries = self.shortcuts.bindings()
        lines = [f"  {key:<16s}  {desc}" for _, key, desc in entries]
        text = "Keyboard Shortcuts:\n\n" + "\n".join(lines)
        QMessageBox.information(self, "Keyboard Shortcuts", text)

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "About JDEngine",
            "JDEngine Translator\n\n"
            "Local Chinese-to-English webnovel translation engine.\n\n"
            "Built with PySide6, SQLAlchemy, and OpenAI-compatible LLMs.",
        )

    # -- Novel selection --

    def _on_novel_changed(self, novel_id: int) -> None:
        """AppState novel changed -> update all content tabs."""
        self.dashboard.set_novel(novel_id)
        self.chapter_list.set_novel(novel_id)
        self.glossary_editor.set_novel(novel_id)
        self.chapter_view.set_novel(novel_id)
        self.postprocess.set_novel(novel_id)
        self.sync_widget.set_novel(novel_id)

    def _on_dashboard_novel_selected(self, novel_id: int) -> None:
        """Dashboard double-click -> drive through AppState."""
        self.app_state.select_novel(novel_id)
        self.sidebar.select_novel_by_id(novel_id)

    # -- Cross-tab navigation --

    def _on_postprocess_requested(self, novel_id: int) -> None:
        self.app_state.select_novel(novel_id)
        self.sidebar.select_novel_by_id(novel_id)
        self.tabs.setCurrentWidget(self.postprocess)

    def _on_postprocess_prepare_requested(self, novel_id: int) -> None:
        self.app_state.select_novel(novel_id)
        self.sidebar.select_novel_by_id(novel_id)
        self.tabs.setCurrentWidget(self.postprocess)
        self.postprocess.run_prepare_for_novel(novel_id)

    def _on_postprocess_open_chapter(self, novel_id: int, chapter_number: int) -> None:
        self.app_state.select_novel(novel_id)
        self.sidebar.select_novel_by_id(novel_id)
        self.chapter_view.focus_chapter(chapter_number)
        self.tabs.setCurrentWidget(self.chapter_view)

    def _on_chapter_list_open(self, chapter_number: int) -> None:
        """Chapter list double-click -> open in Reader tab."""
        self.chapter_view.focus_chapter(chapter_number)
        self.tabs.setCurrentWidget(self.chapter_view)

    # -- Theme --

    def _toggle_theme(self) -> None:
        self._theme.toggle()

    def _on_theme_changed(self, mode: str) -> None:
        is_dark = self._theme.is_dark
        self.sidebar.set_palette(self._theme.palette)
        self.toasts.set_dark_mode(is_dark)
        self.dashboard.set_dark_mode(is_dark)
        self.chapter_list.set_dark_mode(is_dark)
        self.sync_widget.set_dark_mode(is_dark)
        self.log_viewer.set_dark_mode(is_dark)

    # -- Toasts for pipeline events --

    def _toast_pipeline_complete(self, novel_id: int) -> None:
        info = self.app_state.novel_info(novel_id)
        title = info.title if info else f"Novel {novel_id}"
        self.toasts.success(f"Translation complete: {title}")

    def _toast_pipeline_error(self, novel_id: int, chapter_num: int, error: str) -> None:
        self.toasts.error(f"Ch.{chapter_num} error: {error[:80]}")

    def _toast_pipeline_paused(self, novel_id: int) -> None:
        info = self.app_state.novel_info(novel_id)
        title = info.title if info else f"Novel {novel_id}"
        self.toasts.warning(f"Translation paused: {title}")

    # -- Settings --

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self._config, self)
        dialog.exec()

    # -- Refresh --

    def _refresh_current(self) -> None:
        self.app_state.schedule_refresh()

    # -- State persistence --

    def _restore_state(self) -> None:
        """Load persisted window state from QSettings."""
        s = self._settings
        s.beginGroup("window")

        geom = s.value("geometry")
        if geom is not None:
            self.restoreGeometry(geom)

        state = s.value("windowState")
        if state is not None:
            self.restoreState(state)

        splitter_state = s.value("splitterState")
        if splitter_state is not None:
            self.splitter.restoreState(splitter_state)

        tab_idx = s.value("activeTab", defaultValue=0, type=int)
        if 0 <= tab_idx < self.tabs.count():
            self.tabs.setCurrentIndex(tab_idx)

        last_novel = s.value("lastNovelId", defaultValue=None)
        if last_novel is not None:
            try:
                novel_id = int(last_novel)
                # Deferred selection after novel list loads
                self.app_state.novel_list_refreshed.connect(
                    lambda _nid=novel_id: self._select_last_novel(_nid),
                    Qt.ConnectionType.SingleShotConnection,
                )
            except (ValueError, TypeError):
                pass

        s.endGroup()

    def _select_last_novel(self, novel_id: int) -> None:
        """Select the last-used novel after the novel list loads."""
        info = self.app_state.novel_info(novel_id)
        if info is not None:
            self.app_state.select_novel(novel_id)
            self.sidebar.select_novel_by_id(novel_id)

    def _save_state(self) -> None:
        """Persist window state to QSettings."""
        s = self._settings
        s.beginGroup("window")
        s.setValue("geometry", self.saveGeometry())
        s.setValue("windowState", self.saveState())
        s.setValue("splitterState", self.splitter.saveState())
        s.setValue("activeTab", self.tabs.currentIndex())

        novel_id = self.app_state.current_novel_id
        if novel_id is not None:
            s.setValue("lastNovelId", novel_id)
        else:
            s.remove("lastNovelId")

        s.endGroup()

    # -- Cleanup --

    @asyncClose
    async def closeEvent(self, event) -> None:  # noqa: N802
        """Stop active pipelines and cleanly close DB/event bridge."""
        self._save_state()
        self.toasts.dismiss_all()
        self.log_viewer.detach_from_root_logger()

        try:
            await self.dashboard.shutdown()
        except Exception:
            logger.exception("Error during dashboard shutdown")

        try:
            await self.sync_widget.shutdown()
        except Exception:
            logger.exception("Error during sync widget shutdown")

        self._bridge.disconnect_bus()

        try:
            await close_db()
        except Exception:
            logger.exception("Error closing database")

        event.accept()
