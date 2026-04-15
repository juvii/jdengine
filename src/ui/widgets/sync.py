"""Sync tab widget for pushing translated novels to the LNTL website."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from qasync import asyncSlot
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import Novel
from src.modules.ingest.sync import NovelSyncer, SyncProgress, SyncResult
from src.ui.bridge import AsyncBridge
from src.ui.widgets.base import CollapsibleSection, StatusBadge, StyledCard

logger = logging.getLogger(__name__)

_SETTINGS_ORG = "JDEngine"
_SETTINGS_APP = "JDEngineTranslator"
_MAX_HISTORY = 50


class SyncWidget(QWidget):
    """Full sync management tab: connection settings, controls, progress, history."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        bridge: AsyncBridge,
        parent=None,
    ):
        super().__init__(parent)
        self._session_factory = session_factory
        self._bridge = bridge
        self._settings = QSettings(_SETTINGS_ORG, _SETTINGS_APP)
        self._current_novel_id: int | None = None
        self._syncer: NovelSyncer | None = None
        self._sync_task: asyncio.Task | None = None
        self._sync_start_time: float = 0

        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(12)

        # --- Novel selector ---
        novel_row = QHBoxLayout()
        novel_row.addWidget(QLabel("Novel:"))
        self._novel_combo = QComboBox()
        self._novel_combo.currentIndexChanged.connect(self._on_novel_combo_changed)
        novel_row.addWidget(self._novel_combo, stretch=1)
        main_layout.addLayout(novel_row)

        # --- A. Connection Settings (collapsible) ---
        conn_section = CollapsibleSection("Connection Settings", expanded=False)
        conn_card = StyledCard()

        url_row = QHBoxLayout()
        url_row.addWidget(QLabel("URL:"))
        self._url_edit = QLineEdit()
        self._url_edit.setPlaceholderText("https://your-site.com/api/ingest/babel")
        url_row.addWidget(self._url_edit, stretch=1)
        conn_card.content_layout.addLayout(url_row)

        secret_row = QHBoxLayout()
        secret_row.addWidget(QLabel("Secret:"))
        self._secret_edit = QLineEdit()
        self._secret_edit.setEchoMode(QLineEdit.Password)
        secret_row.addWidget(self._secret_edit, stretch=1)
        self._show_secret_btn = QPushButton("Show")
        self._show_secret_btn.setFixedWidth(50)
        self._show_secret_btn.setCheckable(True)
        self._show_secret_btn.toggled.connect(self._toggle_secret_visibility)
        secret_row.addWidget(self._show_secret_btn)
        conn_card.content_layout.addLayout(secret_row)

        batch_row = QHBoxLayout()
        batch_row.addWidget(QLabel("Batch size:"))
        self._batch_spin = QSpinBox()
        self._batch_spin.setRange(10, 200)
        self._batch_spin.setValue(50)
        batch_row.addWidget(self._batch_spin)
        batch_row.addStretch(1)

        self._test_btn = QPushButton("Test Connection")
        self._test_btn.clicked.connect(self._test_connection)
        batch_row.addWidget(self._test_btn)

        self._test_status = QLabel("")
        batch_row.addWidget(self._test_status)
        conn_card.content_layout.addLayout(batch_row)

        conn_section.content_layout.addWidget(conn_card)
        main_layout.addWidget(conn_section)

        # --- B. Sync Controls ---
        ctrl_card = StyledCard("Sync Controls")

        range_row = QHBoxLayout()
        range_row.addWidget(QLabel("Chapter range:"))
        self._from_spin = QSpinBox()
        self._from_spin.setRange(0, 99999)
        self._from_spin.setSpecialValueText("First")
        range_row.addWidget(self._from_spin)
        range_row.addWidget(QLabel("to"))
        self._to_spin = QSpinBox()
        self._to_spin.setRange(0, 99999)
        self._to_spin.setSpecialValueText("Last")
        range_row.addWidget(self._to_spin)

        self._all_chapters_cb = QCheckBox("All chapters")
        self._all_chapters_cb.setChecked(True)
        self._all_chapters_cb.toggled.connect(self._on_all_chapters_toggled)
        range_row.addWidget(self._all_chapters_cb)
        range_row.addStretch(1)
        ctrl_card.content_layout.addLayout(range_row)

        status_row = QHBoxLayout()
        self._status_label = QLabel("Select a novel to see sync status")
        self._status_label.setObjectName("secondary")
        status_row.addWidget(self._status_label, stretch=1)

        self._sync_btn = QPushButton("Sync Now")
        self._sync_btn.setEnabled(False)
        self._sync_btn.clicked.connect(self._start_sync)
        font = self._sync_btn.font()
        font.setWeight(QFont.Weight.DemiBold)
        self._sync_btn.setFont(font)
        status_row.addWidget(self._sync_btn)
        ctrl_card.content_layout.addLayout(status_row)

        main_layout.addWidget(ctrl_card)

        # --- C. Progress (visible only during sync) ---
        self._progress_card = StyledCard("Progress")
        self._progress_card.setVisible(False)

        self._progress_bar = QProgressBar()
        self._progress_bar.setTextVisible(True)
        self._progress_card.content_layout.addWidget(self._progress_bar)

        prog_info_row = QHBoxLayout()
        self._progress_label = QLabel("")
        prog_info_row.addWidget(self._progress_label, stretch=1)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self._cancel_sync)
        prog_info_row.addWidget(self._cancel_btn)
        self._progress_card.content_layout.addLayout(prog_info_row)

        main_layout.addWidget(self._progress_card)

        # --- D. Sync History ---
        history_card = StyledCard("Sync History")

        self._history_table = QTableWidget()
        self._history_table.setColumnCount(6)
        self._history_table.setHorizontalHeaderLabels(
            ["Date/Time", "Novel", "Synced", "Failed", "Duration", "Status"]
        )
        self._history_table.setSelectionBehavior(QTableWidget.SelectRows)
        self._history_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._history_table.setAlternatingRowColors(True)
        header = self._history_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self._history_table.currentCellChanged.connect(self._on_history_selection_changed)
        history_card.content_layout.addWidget(self._history_table)

        hist_btn_row = QHBoxLayout()
        self._retry_btn = QPushButton("Retry Failed")
        self._retry_btn.setEnabled(False)
        self._retry_btn.clicked.connect(self._retry_failed)
        hist_btn_row.addWidget(self._retry_btn)

        self._clear_history_btn = QPushButton("Clear History")
        self._clear_history_btn.clicked.connect(self._clear_history)
        hist_btn_row.addWidget(self._clear_history_btn)
        hist_btn_row.addStretch(1)
        history_card.content_layout.addLayout(hist_btn_row)

        # Error detail area
        self._error_detail = QTextEdit()
        self._error_detail.setReadOnly(True)
        self._error_detail.setMaximumHeight(100)
        self._error_detail.setVisible(False)
        self._error_detail.setPlaceholderText("Select a failed sync to see error details")
        history_card.content_layout.addWidget(self._error_detail)

        main_layout.addWidget(history_card)
        main_layout.addStretch(1)

        # --- Restore persisted settings ---
        self._restore_settings()
        self._load_history()

    # -- Public API --

    def set_novel(self, novel_id: int) -> None:
        idx = self._novel_combo.findData(novel_id)
        if idx >= 0:
            self._novel_combo.setCurrentIndex(idx)
            return
        asyncio.create_task(self._set_novel_after_refresh(novel_id))

    async def _set_novel_after_refresh(self, novel_id: int) -> None:
        await self.refresh_novel_list(select_novel_id=novel_id)
        idx = self._novel_combo.findData(novel_id)
        if idx >= 0:
            self._novel_combo.setCurrentIndex(idx)

    async def refresh_novel_list(self, select_novel_id: int | None = None) -> None:
        current = select_novel_id if select_novel_id is not None else self._current_novel_id

        async with self._session_factory() as session:
            result = await session.execute(select(Novel.id, Novel.title).order_by(Novel.id))
            novels = result.all()

        self._novel_combo.blockSignals(True)
        self._novel_combo.clear()
        for novel_id, title in novels:
            self._novel_combo.addItem(f"[{novel_id}] {title}", novel_id)

        idx = -1
        if current is not None:
            idx = self._novel_combo.findData(current)
        if idx < 0 and self._novel_combo.count() > 0:
            idx = 0
        if idx >= 0:
            self._novel_combo.setCurrentIndex(idx)
            self._current_novel_id = int(self._novel_combo.itemData(idx))
        else:
            self._current_novel_id = None

        self._novel_combo.blockSignals(False)
        self._update_sync_status()

    def _on_novel_combo_changed(self, *_args) -> None:
        value = self._novel_combo.currentData()
        if value is None:
            return
        self._current_novel_id = int(value)
        self._update_sync_status()

    def set_dark_mode(self, is_dark: bool) -> None:
        # Update any status badges in history
        for row in range(self._history_table.rowCount()):
            badge = self._history_table.cellWidget(row, 5)
            if isinstance(badge, StatusBadge):
                badge.set_dark_mode(is_dark)

    async def shutdown(self) -> None:
        if self._sync_task and not self._sync_task.done():
            if self._syncer:
                self._syncer.request_cancel()
            self._sync_task.cancel()
            try:
                await self._sync_task
            except (asyncio.CancelledError, Exception):
                pass
        self._save_settings()

    # -- Connection settings --

    def _toggle_secret_visibility(self, checked: bool) -> None:
        self._secret_edit.setEchoMode(QLineEdit.Normal if checked else QLineEdit.Password)
        self._show_secret_btn.setText("Hide" if checked else "Show")

    @asyncSlot()
    async def _test_connection(self) -> None:
        url = self._url_edit.text().strip()
        secret = self._secret_edit.text().strip()
        if not url or not secret:
            self._test_status.setText("URL and secret required")
            return

        self._test_btn.setEnabled(False)
        self._test_status.setText("Testing...")

        syncer = NovelSyncer(self._session_factory, url, secret)
        ok, msg = await syncer.test_connection()

        self._test_status.setText(msg if len(msg) < 60 else msg[:57] + "...")
        self._test_status.setStyleSheet(f"color: {'#4caf50' if ok else '#f44336'};")
        self._test_btn.setEnabled(True)

    # -- Sync controls --

    def _on_all_chapters_toggled(self, checked: bool) -> None:
        self._from_spin.setEnabled(not checked)
        self._to_spin.setEnabled(not checked)

    def _update_sync_status(self) -> None:
        if self._current_novel_id is None:
            self._status_label.setText("Select a novel to see sync status")
            self._sync_btn.setEnabled(False)
            return
        asyncio.create_task(self._load_sync_status())

    async def _load_sync_status(self) -> None:
        if self._current_novel_id is None:
            return
        url = self._url_edit.text().strip()
        secret = self._secret_edit.text().strip()
        syncer = NovelSyncer(self._session_factory, url or "http://localhost", secret or "dummy")
        status = await syncer.get_sync_status(self._current_novel_id)

        total = status["total"]
        translated = status["translated"]
        min_ch = status["min_chapter"]
        max_ch = status["max_chapter"]

        self._status_label.setText(
            f"{translated} translated chapters ready to sync (of {total} total)"
            + (f" — range: {min_ch}-{max_ch}" if min_ch is not None else "")
        )

        if min_ch is not None and max_ch is not None:
            self._from_spin.setRange(min_ch, max_ch)
            self._to_spin.setRange(min_ch, max_ch)
            self._from_spin.setValue(min_ch)
            self._to_spin.setValue(max_ch)

        can_sync = translated > 0 and bool(self._url_edit.text().strip()) and bool(self._secret_edit.text().strip())
        self._sync_btn.setEnabled(can_sync and self._sync_task is None)

    # -- Sync execution --

    @asyncSlot()
    async def _start_sync(self) -> None:
        if self._current_novel_id is None:
            return

        url = self._url_edit.text().strip()
        secret = self._secret_edit.text().strip()
        if not url or not secret:
            self._status_label.setText("Configure URL and secret first")
            return

        self._save_settings()
        self._syncer = NovelSyncer(
            self._session_factory,
            url,
            secret,
            batch_size=self._batch_spin.value(),
        )

        chapter_from = None if self._all_chapters_cb.isChecked() else self._from_spin.value() or None
        chapter_to = None if self._all_chapters_cb.isChecked() else self._to_spin.value() or None

        self._sync_btn.setEnabled(False)
        self._progress_card.setVisible(True)
        self._progress_bar.setValue(0)
        self._progress_label.setText("Starting sync...")
        self._sync_start_time = time.monotonic()

        self._sync_task = asyncio.create_task(
            self._run_sync(self._current_novel_id, chapter_from, chapter_to)
        )

    async def _run_sync(self, novel_id: int, chapter_from: int | None, chapter_to: int | None) -> None:
        try:
            result = await self._syncer.sync_novel(
                novel_id,
                chapter_from=chapter_from,
                chapter_to=chapter_to,
                on_progress=self._on_sync_progress,
            )
            self._on_sync_complete(novel_id, result)
        except Exception as exc:
            logger.exception("Sync failed")
            self._on_sync_error(novel_id, str(exc))
        finally:
            self._sync_task = None
            self._syncer = None
            self._sync_btn.setEnabled(self._current_novel_id is not None)

    def _on_sync_progress(self, progress: SyncProgress) -> None:
        self._progress_bar.setMaximum(progress.total_batches)
        self._progress_bar.setValue(progress.batch)

        elapsed = time.monotonic() - self._sync_start_time
        minutes = int(elapsed) // 60
        seconds = int(elapsed) % 60

        skipped_str = f", {progress.chapters_skipped} skipped" if progress.chapters_skipped else ""
        self._progress_label.setText(
            f"Batch {progress.batch}/{progress.total_batches} "
            f"-- {progress.chapters_synced}/{progress.chapters_total} synced{skipped_str} "
            f"-- {minutes}m {seconds:02d}s elapsed"
        )

    def _on_sync_complete(self, novel_id: int, result: SyncResult) -> None:
        self._progress_card.setVisible(False)

        if result.chapters_failed > 0:
            status = "partial"
        elif result.errors:
            status = "failed"
        else:
            status = "success"

        self._add_history_entry(
            novel_id=novel_id,
            chapters_synced=result.chapters_synced,
            chapters_skipped=result.chapters_skipped,
            chapters_failed=result.chapters_failed,
            duration=result.duration_seconds,
            status=status,
            errors=result.errors,
            failed_chapters=result.failed_chapters,
        )

    def _on_sync_error(self, novel_id: int, error: str) -> None:
        self._progress_card.setVisible(False)
        self._add_history_entry(
            novel_id=novel_id,
            chapters_synced=0,
            chapters_skipped=0,
            chapters_failed=0,
            duration=time.monotonic() - self._sync_start_time,
            status="failed",
            errors=[error],
            failed_chapters=[],
        )

    def _cancel_sync(self) -> None:
        if self._syncer:
            self._syncer.request_cancel()
            self._progress_label.setText("Cancelling...")

    # -- Retry failed --

    @asyncSlot()
    async def _retry_failed(self) -> None:
        """Re-run sync for the novel from a failed history entry.

        The sync engine automatically skips already-synced chapters,
        so this effectively retries only what failed.
        """
        row = self._history_table.currentRow()
        if row < 0:
            return

        entry = self._get_history_entry(row)
        if not entry or not entry.get("failed_chapters"):
            return

        novel_id = entry["novel_id"]

        url = self._url_edit.text().strip()
        secret = self._secret_edit.text().strip()
        if not url or not secret:
            return

        self._syncer = NovelSyncer(
            self._session_factory,
            url,
            secret,
            batch_size=self._batch_spin.value(),
        )

        self._sync_btn.setEnabled(False)
        self._progress_card.setVisible(True)
        self._progress_bar.setValue(0)
        self._progress_label.setText("Retrying failed chapters...")
        self._sync_start_time = time.monotonic()

        self._sync_task = asyncio.create_task(
            self._run_sync(novel_id, chapter_from=None, chapter_to=None)
        )

    # -- History management --

    def _novel_display_name(self, novel_id: int) -> str:
        idx = self._novel_combo.findData(novel_id)
        if idx >= 0:
            return self._novel_combo.itemText(idx)
        return f"Novel #{novel_id}"

    def _add_history_entry(
        self,
        novel_id: int,
        chapters_synced: int,
        chapters_skipped: int,
        chapters_failed: int,
        duration: float,
        status: str,
        errors: list[str],
        failed_chapters: list[int],
    ) -> None:
        novel_name = self._novel_display_name(novel_id)
        entry = {
            "timestamp": datetime.now().isoformat(),
            "novel_id": novel_id,
            "novel_name": novel_name,
            "chapters_synced": chapters_synced,
            "chapters_skipped": chapters_skipped,
            "chapters_failed": chapters_failed,
            "duration": round(duration, 1),
            "status": status,
            "errors": errors,
            "failed_chapters": failed_chapters,
        }

        # Insert at top of table
        row = 0
        self._history_table.insertRow(row)

        dt = datetime.fromisoformat(entry["timestamp"])
        self._history_table.setItem(row, 0, QTableWidgetItem(dt.strftime("%Y-%m-%d %H:%M")))
        self._history_table.setItem(row, 1, QTableWidgetItem(novel_name))
        self._history_table.setItem(row, 2, QTableWidgetItem(str(chapters_synced)))
        self._history_table.setItem(row, 3, QTableWidgetItem(str(chapters_failed)))

        minutes = int(duration) // 60
        seconds = int(duration) % 60
        self._history_table.setItem(row, 4, QTableWidgetItem(f"{minutes}m {seconds:02d}s"))

        badge = StatusBadge(status, status if status != "partial" else "warning")
        self._history_table.setCellWidget(row, 5, badge)

        # Store entry data for retrieval
        item = self._history_table.item(row, 0)
        item.setData(Qt.UserRole, json.dumps(entry))

        # Trim excess history
        while self._history_table.rowCount() > _MAX_HISTORY:
            self._history_table.removeRow(self._history_table.rowCount() - 1)

        self._save_history()

    def _get_history_entry(self, row: int) -> dict | None:
        item = self._history_table.item(row, 0)
        if item is None:
            return None
        data = item.data(Qt.UserRole)
        if data:
            return json.loads(data)
        return None

    def _on_history_selection_changed(self, row: int, *_args) -> None:
        entry = self._get_history_entry(row) if row >= 0 else None
        if entry and (entry.get("errors") or entry.get("failed_chapters")):
            self._error_detail.setVisible(True)
            lines = list(entry.get("errors", []))
            failed = entry.get("failed_chapters", [])
            if failed:
                lines.append(f"Failed chapters: {failed}")
            self._error_detail.setPlainText("\n".join(lines))
            self._retry_btn.setEnabled(bool(failed))
        else:
            self._error_detail.setVisible(False)
            self._retry_btn.setEnabled(False)

    def _clear_history(self) -> None:
        self._history_table.setRowCount(0)
        self._error_detail.setVisible(False)
        self._retry_btn.setEnabled(False)
        self._save_history()

    # -- Persistence --

    def _save_settings(self) -> None:
        self._settings.beginGroup("sync")
        self._settings.setValue("url", self._url_edit.text())
        self._settings.setValue("secret", self._secret_edit.text())
        self._settings.setValue("batch_size", self._batch_spin.value())
        self._settings.endGroup()

    def _restore_settings(self) -> None:
        self._settings.beginGroup("sync")
        url = self._settings.value("url", "https://your-site.com/api/ingest/babel")
        self._url_edit.setText(url)
        secret = self._settings.value("secret", "")
        self._secret_edit.setText(secret)
        batch = self._settings.value("batch_size", 50, type=int)
        self._batch_spin.setValue(batch)
        self._settings.endGroup()

    def _save_history(self) -> None:
        entries = []
        for row in range(self._history_table.rowCount()):
            entry = self._get_history_entry(row)
            if entry:
                entries.append(entry)
        self._settings.setValue("sync/history", json.dumps(entries[:_MAX_HISTORY]))

    def _load_history(self) -> None:
        raw = self._settings.value("sync/history", "[]")
        try:
            entries = json.loads(raw) if isinstance(raw, str) else []
        except (json.JSONDecodeError, TypeError):
            entries = []

        for entry in entries:
            row = self._history_table.rowCount()
            self._history_table.insertRow(row)

            try:
                dt = datetime.fromisoformat(entry["timestamp"])
                self._history_table.setItem(row, 0, QTableWidgetItem(dt.strftime("%Y-%m-%d %H:%M")))
            except (KeyError, ValueError):
                self._history_table.setItem(row, 0, QTableWidgetItem("?"))

            self._history_table.setItem(row, 1, QTableWidgetItem(entry.get("novel_name", f"Novel #{entry.get('novel_id', '?')}")))
            self._history_table.setItem(row, 2, QTableWidgetItem(str(entry.get("chapters_synced", 0))))
            self._history_table.setItem(row, 3, QTableWidgetItem(str(entry.get("chapters_failed", 0))))

            duration = entry.get("duration", 0)
            minutes = int(duration) // 60
            seconds = int(duration) % 60
            self._history_table.setItem(row, 4, QTableWidgetItem(f"{minutes}m {seconds:02d}s"))

            status = entry.get("status", "idle")
            badge = StatusBadge(status, status if status != "partial" else "warning")
            self._history_table.setCellWidget(row, 5, badge)

            item = self._history_table.item(row, 0)
            item.setData(Qt.UserRole, json.dumps(entry))
