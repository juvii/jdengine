"""Postprocess workflow widget."""

from __future__ import annotations

import asyncio
import logging

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qasync import asyncSlot
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.config import JDEngineConfig
from src.core.models import IssueStatus, Novel
from src.modules.postprocess.engine import PostprocessEngine
from src.ui.bridge import AsyncBridge

logger = logging.getLogger(__name__)


class PostprocessWidget(QWidget):
    """GUI controls for scan/fix/rerun/gate/prepare workflow."""

    open_chapter_requested = Signal(int, int)  # novel_id, chapter_number

    COL_CHAPTER = 0
    COL_ISSUE = 1
    COL_SEVERITY = 2
    COL_ACTION = 3
    COL_STATUS = 4
    COL_BLOCKING = 5

    _SEVERITY_COLORS: dict[str, str] = {
        "critical": "#f44336",
        "high": "#ff9800",
        "medium": "#ffc107",
        "low": "#4caf50",
        "info": "#4a9eff",
    }

    def __init__(
        self,
        config: JDEngineConfig,
        session_factory: async_sessionmaker[AsyncSession],
        bridge: AsyncBridge,
        parent=None,
    ):
        super().__init__(parent)
        self._config = config
        self._session_factory = session_factory
        self._bridge = bridge
        self._engine = PostprocessEngine(config, session_factory)

        self._current_novel_id: int | None = None
        self._current_run_id: int | None = None
        self._issues: list[dict] = []
        self._busy = False

        main_layout = QVBoxLayout(self)

        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("Novel:"))
        self.novel_combo = QComboBox()
        self.novel_combo.currentIndexChanged.connect(self._on_novel_changed)
        top_row.addWidget(self.novel_combo, stretch=2)

        top_row.addWidget(QLabel("Rerun provider:"))
        self.profile_combo = QComboBox()
        provider_names = sorted(config.api.keys())
        for name in provider_names:
            self.profile_combo.addItem(name, name)
        preferred = config.postprocess.local_provider_profile
        idx = self.profile_combo.findData(preferred)
        if idx >= 0:
            self.profile_combo.setCurrentIndex(idx)
        top_row.addWidget(self.profile_combo, stretch=1)

        top_row.addWidget(QLabel("Cleanup provider:"))
        self.cleanup_provider_combo = QComboBox()
        for name in provider_names:
            self.cleanup_provider_combo.addItem(name, name)
        cleanup_preferred = config.postprocess.cleanup_provider
        cleanup_idx = self.cleanup_provider_combo.findData(cleanup_preferred)
        if cleanup_idx >= 0:
            self.cleanup_provider_combo.setCurrentIndex(cleanup_idx)
        top_row.addWidget(self.cleanup_provider_combo, stretch=1)

        top_row.addWidget(QLabel("Issue filter:"))
        self.filter_combo = QComboBox()
        self.filter_combo.addItem("Open + Blocked", "open_or_blocked")
        self.filter_combo.addItem("Open", "open")
        self.filter_combo.addItem("Blocked", "blocked")
        self.filter_combo.addItem("Resolved", "resolved")
        self.filter_combo.currentIndexChanged.connect(lambda *_: asyncio.create_task(self._refresh_issues()))
        top_row.addWidget(self.filter_combo)

        main_layout.addLayout(top_row)

        opts_row = QHBoxLayout()
        opts_row.addWidget(QLabel("Title mode:"))
        self.title_mode_combo = QComboBox()
        self.title_mode_combo.addItem("Source", "source")
        self.title_mode_combo.addItem("Chapter", "chapter")
        opts_row.addWidget(self.title_mode_combo)

        self.glossary_enforce = QCheckBox("Glossary enforce")
        self.glossary_enforce.setChecked(False)
        opts_row.addWidget(self.glossary_enforce)

        self.json_unwrap = QCheckBox("JSON unwrap")
        self.json_unwrap.setChecked(True)
        opts_row.addWidget(self.json_unwrap)

        opts_row.addWidget(QLabel("Rerun jobs:"))
        self.jobs_spin = QSpinBox()
        self.jobs_spin.setRange(1, 32)
        self.jobs_spin.setValue(max(1, int(config.postprocess.rerun_jobs)))
        opts_row.addWidget(self.jobs_spin)

        opts_row.addWidget(QLabel("Export:"))
        self.export_combo = QComboBox()
        self.export_combo.addItem("Markdown", "markdown")
        self.export_combo.addItem("EPUB", "epub")
        self.export_combo.addItem("Both", "both")
        opts_row.addWidget(self.export_combo)
        opts_row.addStretch(1)

        main_layout.addLayout(opts_row)

        action_row = QHBoxLayout()
        self.scan_btn = QPushButton("Scan")
        self.fix_btn = QPushButton("Apply Code Fixes")
        self.llm_cleanup_btn = QPushButton("LLM Cleanup")
        self.llm_cleanup_btn.setToolTip("Run fragment-level LLM cleanup on residual CJK characters")
        self.queue_btn = QPushButton("Queue Reruns")
        self.run_btn = QPushButton("Run Queue")
        self.rescan_btn = QPushButton("Re-Scan")
        self.gate_btn = QPushButton("Evaluate Gate")
        self.prepare_btn = QPushButton("Prepare Export")

        self.dry_run_checkbox = QCheckBox("Dry Run")
        self.dry_run_checkbox.setToolTip("Preview fixes without applying them")
        self.dry_run_checkbox.setChecked(False)

        self.scan_btn.clicked.connect(self.scan_novel)
        self.fix_btn.clicked.connect(self.apply_fixes)
        self.llm_cleanup_btn.clicked.connect(self.llm_cleanup)
        self.queue_btn.clicked.connect(self.queue_reruns)
        self.run_btn.clicked.connect(self.run_queue)
        self.rescan_btn.clicked.connect(self.rescan)
        self.gate_btn.clicked.connect(self.evaluate_gate)
        self.prepare_btn.clicked.connect(self.prepare_export)

        action_row.addWidget(self.scan_btn)
        action_row.addWidget(self.fix_btn)
        action_row.addWidget(self.dry_run_checkbox)
        action_row.addWidget(self.llm_cleanup_btn)
        action_row.addWidget(self.queue_btn)
        action_row.addWidget(self.run_btn)
        action_row.addWidget(self.rescan_btn)
        action_row.addWidget(self.gate_btn)
        action_row.addWidget(self.prepare_btn)
        action_row.addStretch(1)
        main_layout.addLayout(action_row)

        chapter_row = QHBoxLayout()
        self.open_chapter_btn = QPushButton("Open Chapter")
        self.mark_manual_btn = QPushButton("Mark Manual Source Repaired")
        self.rerun_selected_btn = QPushButton("Rerun Selected")
        self.llm_cleanup_selected_btn = QPushButton("LLM Cleanup Selected")
        self.llm_cleanup_selected_btn.setToolTip("Run LLM cleanup on selected chapters only")

        self.open_chapter_btn.clicked.connect(self.open_selected_chapter)
        self.mark_manual_btn.clicked.connect(self.mark_manual_repaired)
        self.rerun_selected_btn.clicked.connect(self.rerun_selected)
        self.llm_cleanup_selected_btn.clicked.connect(self.llm_cleanup_selected)

        chapter_row.addWidget(self.open_chapter_btn)
        chapter_row.addWidget(self.mark_manual_btn)
        chapter_row.addWidget(self.rerun_selected_btn)
        chapter_row.addWidget(self.llm_cleanup_selected_btn)
        chapter_row.addStretch(1)
        main_layout.addLayout(chapter_row)

        self.metrics_label = QLabel("Open: 0 | Blocking: 0 | Queued: 0 | Failed: 0 | Ready: unknown")
        self.status_label = QLabel("Ready")
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 0)  # indeterminate by default
        main_layout.addWidget(self.metrics_label)
        main_layout.addWidget(self.progress_bar)
        main_layout.addWidget(self.status_label)

        self.issue_table = QTableWidget(0, 6)
        self.issue_table.setHorizontalHeaderLabels(
            ["Chapter", "Issue", "Severity", "Action", "Status", "Blocking"]
        )
        self.issue_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.issue_table.setSelectionMode(QTableWidget.ExtendedSelection)
        self.issue_table.setAlternatingRowColors(True)
        self.issue_table.horizontalHeader().setStretchLastSection(True)
        main_layout.addWidget(self.issue_table, stretch=1)

        bridge.postprocess_started.connect(self._on_postprocess_started)
        bridge.postprocess_progress.connect(self._on_postprocess_progress)
        bridge.postprocess_issues_updated.connect(self._on_issues_updated)
        bridge.postprocess_rerun_result.connect(self._on_rerun_result)
        bridge.postprocess_complete.connect(self._on_postprocess_complete)
        bridge.postprocess_error.connect(self._on_postprocess_error)
        bridge.novel_added.connect(self._on_novel_added)

        asyncio.create_task(self._initialize())

    async def _initialize(self) -> None:
        await self.refresh_novel_list()
        if self._current_novel_id is not None:
            await self._refresh_issues()

    async def refresh_novel_list(self, select_novel_id: int | None = None) -> None:
        current = select_novel_id if select_novel_id is not None else self._current_novel_id

        async with self._session_factory() as session:
            result = await session.execute(select(Novel.id, Novel.title).order_by(Novel.id))
            novels = result.all()

        self.novel_combo.blockSignals(True)
        self.novel_combo.clear()
        for novel_id, title in novels:
            self.novel_combo.addItem(f"[{novel_id}] {title}", novel_id)

        idx = -1
        if current is not None:
            idx = self.novel_combo.findData(current)
        if idx < 0 and self.novel_combo.count() > 0:
            idx = 0
        if idx >= 0:
            self.novel_combo.setCurrentIndex(idx)
            self._current_novel_id = int(self.novel_combo.itemData(idx))
        else:
            self._current_novel_id = None

        self.novel_combo.blockSignals(False)

    def set_novel(self, novel_id: int) -> None:
        idx = self.novel_combo.findData(novel_id)
        if idx >= 0:
            self.novel_combo.setCurrentIndex(idx)
            return
        asyncio.create_task(self._set_novel_after_refresh(novel_id))

    async def _set_novel_after_refresh(self, novel_id: int) -> None:
        await self.refresh_novel_list(select_novel_id=novel_id)
        idx = self.novel_combo.findData(novel_id)
        if idx >= 0:
            self.novel_combo.setCurrentIndex(idx)
            await self._refresh_issues()

    def _on_novel_changed(self, *_args) -> None:
        value = self.novel_combo.currentData()
        if value is None:
            return
        self._current_novel_id = int(value)
        asyncio.create_task(self._refresh_issues())

    def _on_novel_added(self, novel_id: int) -> None:
        asyncio.create_task(self.refresh_novel_list(select_novel_id=novel_id))

    def _selected_issue_rows(self) -> list[int]:
        return sorted({index.row() for index in self.issue_table.selectionModel().selectedRows()})

    def _selected_issues(self) -> list[dict]:
        return [self._issues[row] for row in self._selected_issue_rows() if 0 <= row < len(self._issues)]

    async def _refresh_issues(self) -> None:
        novel_id = self._current_novel_id
        if novel_id is None:
            self._issues = []
            self.issue_table.setRowCount(0)
            return

        status_filter = str(self.filter_combo.currentData())
        self._issues = await self._engine.fetch_issues(novel_id, status=status_filter)
        self.issue_table.setRowCount(len(self._issues))

        for row_idx, item in enumerate(self._issues):
            self.issue_table.setItem(row_idx, self.COL_CHAPTER, QTableWidgetItem(str(item["chapter_number"])))
            self.issue_table.setItem(row_idx, self.COL_ISSUE, QTableWidgetItem(item["issue_type"]))

            severity_text = item["severity"]
            severity_item = QTableWidgetItem(severity_text)
            color_hex = self._SEVERITY_COLORS.get(severity_text.lower())
            if color_hex:
                severity_item.setForeground(QColor(color_hex))
            self.issue_table.setItem(row_idx, self.COL_SEVERITY, severity_item)

            self.issue_table.setItem(row_idx, self.COL_ACTION, QTableWidgetItem(item["action_type"]))
            self.issue_table.setItem(row_idx, self.COL_STATUS, QTableWidgetItem(item["status"]))
            self.issue_table.setItem(
                row_idx,
                self.COL_BLOCKING,
                QTableWidgetItem("yes" if item.get("blocking") else "no"),
            )

        open_count = sum(1 for issue in self._issues if issue["status"] in {"open", "blocked"})
        blocking_count = sum(
            1
            for issue in self._issues
            if issue["status"] in {"open", "blocked"} and bool(issue.get("blocking"))
        )
        self.metrics_label.setText(
            f"Open: {open_count} | Blocking: {blocking_count} | "
            f"Queued: - | Failed: - | Ready: {'unknown' if self._current_run_id is None else 'see gate'}"
        )

    async def _run_guarded(self, label: str, coro) -> None:
        if self._busy:
            self.status_label.setText("Another postprocess action is running")
            return
        self._busy = True
        self.status_label.setText(f"Running {label}...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # indeterminate
        try:
            await coro
        except Exception as exc:
            logger.exception("Postprocess action failed: %s", label)
            self.status_label.setText(f"{label} failed: {exc}")
        finally:
            self._busy = False
            self.progress_bar.setVisible(False)

    @asyncSlot()
    async def scan_novel(self) -> None:
        novel_id = self._current_novel_id
        if novel_id is None:
            return

        async def _run() -> None:
            result = await self._engine.scan_novel(novel_id, created_by="gui")
            self._current_run_id = int(result["run_id"])
            self.status_label.setText(
                f"Scan done: run {result['run_id']} | open={result['open_count']} | blocking={result['blocking_count']}"
            )
            await self._refresh_issues()

        await self._run_guarded("scan", _run())

    @asyncSlot()
    async def apply_fixes(self) -> None:
        novel_id = self._current_novel_id
        if novel_id is None:
            return

        async def _run() -> None:
            is_dry_run = self.dry_run_checkbox.isChecked()
            result = await self._engine.apply_code_fixes(
                novel_id,
                run_id=self._current_run_id,
                title_mode=str(self.title_mode_combo.currentData()),
                fix_titles=True,
                glossary_enforce=self.glossary_enforce.isChecked(),
                apply_json_unwrap=self.json_unwrap.isChecked(),
                dry_run=is_dry_run,
            )
            self._current_run_id = int(result["run_id"])
            dry_prefix = "[DRY RUN] " if is_dry_run else ""
            updates_total = int(result["title_updates"]) + int(result["glossary_chapters_updated"]) + int(
                result["json_unwrap_updates"]
            )
            if updates_total == 0:
                pending = await self._engine.fetch_issues(
                    novel_id,
                    run_id=self._current_run_id,
                    status="open_or_blocked",
                )
                source_blocked = sum(
                    1 for item in pending if item["issue_type"] == "source_tiny_or_title_only"
                )
                if source_blocked > 0:
                    self.status_label.setText(
                        f"{dry_prefix}No auto-fixes applied. {source_blocked} source-corrupt chapter(s) "
                        "need manual source edits in Chapter View (toggle 'Edit Source')."
                    )
                else:
                    self.status_label.setText(f"{dry_prefix}No auto-fixable issues found in current scope.")
            else:
                self.status_label.setText(
                    f"{dry_prefix}Fix done: titles={result['title_updates']} glossary={result['glossary_replacements']} "
                    f"json={result['json_unwrap_updates']}"
                )
            await self._refresh_issues()

        await self._run_guarded("fix", _run())

    @asyncSlot()
    async def queue_reruns(self) -> None:
        novel_id = self._current_novel_id
        if novel_id is None:
            return

        async def _run() -> None:
            result = await self._engine.queue_reruns(
                novel_id,
                run_id=self._current_run_id,
                provider_profile=str(self.profile_combo.currentData()),
            )
            self._current_run_id = int(result["run_id"])
            if int(result["queued"]) == 0:
                self.status_label.setText(
                    "Queued 0 reruns. No rerunnable issues in current scope/filter."
                )
            else:
                self.status_label.setText(
                    f"Queued {result['queued']} reruns with profile {result['provider_profile']}"
                )

        await self._run_guarded("queue", _run())

    @asyncSlot()
    async def run_queue(self) -> None:
        novel_id = self._current_novel_id
        if novel_id is None:
            return

        async def _run() -> None:
            result = await self._engine.run_reruns(
                novel_id,
                run_id=self._current_run_id,
                jobs=int(self.jobs_spin.value()),
            )
            self._current_run_id = int(result["run_id"])
            self.status_label.setText(
                f"Reruns done: ok={result['succeeded']} failed={result['failed']} skipped={result['skipped']}"
            )
            await self._refresh_issues()

        await self._run_guarded("run queue", _run())

    @asyncSlot()
    async def rescan(self) -> None:
        await self.scan_novel()

    @asyncSlot()
    async def evaluate_gate(self) -> None:
        novel_id = self._current_novel_id
        if novel_id is None:
            return

        async def _run() -> None:
            result = await self._engine.gate_novel(novel_id, run_id=self._current_run_id)
            self._current_run_id = int(result["run_id"])
            self.status_label.setText(
                f"Gate: ready={result['ready']} open={result['open_count']} blocking={result['blocking_count']}"
            )
            await self._refresh_issues()

        await self._run_guarded("gate", _run())

    @asyncSlot()
    async def prepare_export(self) -> None:
        await self._prepare_export_impl()

    async def _prepare_export_impl(self) -> None:
        novel_id = self._current_novel_id
        if novel_id is None:
            return

        async def _run() -> None:
            result = await self._engine.prepare_novel(
                novel_id,
                provider_profile=str(self.profile_combo.currentData()),
                jobs=int(self.jobs_spin.value()),
                export_format=str(self.export_combo.currentData()),
                title_mode=str(self.title_mode_combo.currentData()),
                glossary_enforce=self.glossary_enforce.isChecked(),
                created_by="gui",
            )
            self._current_run_id = int(result["run_id"])
            self.status_label.setText(
                f"Prepare complete: ready={result['ready']} | manifest={result['manifest_path']}"
            )
            await self._refresh_issues()

        await self._run_guarded("prepare", _run())

    @asyncSlot()
    async def open_selected_chapter(self) -> None:
        novel_id = self._current_novel_id
        if novel_id is None:
            return
        selected = self._selected_issues()
        if not selected:
            return
        chapter_number = int(selected[0]["chapter_number"])
        self.open_chapter_requested.emit(novel_id, chapter_number)

    @asyncSlot()
    async def mark_manual_repaired(self) -> None:
        selected = self._selected_issues()
        if not selected:
            return

        async def _run() -> None:
            changed = 0
            for issue in selected:
                if issue["issue_type"] != "source_tiny_or_title_only":
                    continue
                ok = await self._engine.set_issue_status(
                    int(issue["id"]),
                    IssueStatus.RESOLVED,
                    note="Manually repaired source text",
                )
                if ok:
                    changed += 1
            self.status_label.setText(f"Marked {changed} source-corrupt issues as resolved")
            await self._refresh_issues()

        await self._run_guarded("manual resolve", _run())

    @asyncSlot()
    async def rerun_selected(self) -> None:
        novel_id = self._current_novel_id
        if novel_id is None:
            return

        selected = self._selected_issues()
        if not selected:
            return

        chapter_numbers = {int(item["chapter_number"]) for item in selected}

        async def _run() -> None:
            queue_result = await self._engine.queue_reruns(
                novel_id,
                run_id=self._current_run_id,
                provider_profile=str(self.profile_combo.currentData()),
                chapter_numbers=chapter_numbers,
            )
            self._current_run_id = int(queue_result["run_id"])
            if int(queue_result["queued"]) == 0:
                self.status_label.setText(
                    "Selected chapters are not rerunnable (or already queued/running)."
                )
                await self._refresh_issues()
                return

            run_result = await self._engine.run_reruns(
                novel_id,
                run_id=self._current_run_id,
                jobs=int(self.jobs_spin.value()),
                chapter_numbers=chapter_numbers,
            )
            self.status_label.setText(
                f"Selected rerun: queued={queue_result['queued']} ok={run_result['succeeded']} "
                f"failed={run_result['failed']}"
            )
            await self._refresh_issues()

        await self._run_guarded("rerun selected", _run())

    async def _run_llm_cleanup_impl(
        self,
        novel_id: int,
        chapter_numbers: set[int] | None = None,
    ) -> None:
        """Shared implementation for both full and selected LLM cleanup.

        Two-phase flow: propose (LLM calls) -> preview dialog -> apply accepted.
        """
        from src.ui.dialogs.cleanup_preview_dialog import CleanupPreviewDialog

        cleanup_provider = str(self.cleanup_provider_combo.currentData())

        # Phase 1: Propose (runs LLM batches, shows progress)
        proposal_set = await self._engine.propose_llm_cleanup(
            novel_id,
            run_id=self._current_run_id,
            provider_profile=cleanup_provider,
            chapter_numbers=chapter_numbers,
            jobs=int(self.jobs_spin.value()),
        )

        if proposal_set is None:
            self._current_run_id = await self._engine._resolve_run_id(
                novel_id, self._current_run_id,
            )
            scope = "selected" if chapter_numbers else "all"
            self.status_label.setText(f"LLM Cleanup ({scope}): no CJK fragments found")
            return

        self._current_run_id = proposal_set.run_id

        # Phase 2: Show preview dialog
        dialog = CleanupPreviewDialog(proposal_set, parent=self)
        if dialog.exec() != CleanupPreviewDialog.Accepted:
            self.status_label.setText("LLM Cleanup: cancelled by user")
            return

        accepted = dialog.get_accepted_proposals()
        if not accepted:
            self.status_label.setText("LLM Cleanup: no proposals selected")
            return

        # Phase 3: Apply accepted proposals
        result = await self._engine.apply_llm_cleanup(proposal_set, accepted)
        self._current_run_id = int(result["run_id"])
        scope = "selected" if chapter_numbers else "all"
        self.status_label.setText(
            f"LLM Cleanup ({scope}): "
            f"applied={result['replacements_applied']}/{len(proposal_set.proposals)} "
            f"chapters={result['chapters_processed']} "
            f"resolved={result['issues_resolved']}"
        )
        await self._refresh_issues()

    @asyncSlot()
    async def llm_cleanup(self) -> None:
        """Run LLM cleanup on all stray CJK issues for the current novel."""
        novel_id = self._current_novel_id
        if novel_id is None:
            return
        await self._run_guarded("llm cleanup", self._run_llm_cleanup_impl(novel_id))

    @asyncSlot()
    async def llm_cleanup_selected(self) -> None:
        """Run LLM cleanup on selected chapters only."""
        novel_id = self._current_novel_id
        if novel_id is None:
            return
        selected = self._selected_issues()
        if not selected:
            return
        chapter_numbers = {int(item["chapter_number"]) for item in selected}
        await self._run_guarded(
            "llm cleanup selected",
            self._run_llm_cleanup_impl(novel_id, chapter_numbers),
        )

    def run_prepare_for_novel(self, novel_id: int) -> None:
        self.set_novel(novel_id)
        asyncio.create_task(self._prepare_export_impl())

    def _on_postprocess_started(self, novel_id: int, run_id: int) -> None:
        if self._current_novel_id == novel_id:
            self._current_run_id = run_id
            self.status_label.setText(f"Postprocess started (run {run_id})")

    def _on_postprocess_progress(self, novel_id: int, run_id: int, stage: str) -> None:
        if self._current_novel_id == novel_id:
            self._current_run_id = run_id
            self.status_label.setText(f"Run {run_id}: {stage}")

    def _on_issues_updated(self, novel_id: int, run_id: int, open_count: int, blocking_count: int) -> None:
        if self._current_novel_id == novel_id:
            self._current_run_id = run_id
            self.metrics_label.setText(
                f"Open: {open_count} | Blocking: {blocking_count} | "
                f"Queued: - | Failed: - | Ready: see gate"
            )
            asyncio.create_task(self._refresh_issues())

    def _on_rerun_result(self, novel_id: int, run_id: int, attempt_id: int, status: str) -> None:
        if self._current_novel_id == novel_id:
            self._current_run_id = run_id
            self.status_label.setText(f"Run {run_id} attempt {attempt_id}: {status}")

    def _on_postprocess_complete(self, novel_id: int, run_id: int, ready_passed: bool) -> None:
        if self._current_novel_id == novel_id:
            self._current_run_id = run_id
            self.status_label.setText(f"Run {run_id} complete | ready={ready_passed}")
            asyncio.create_task(self._refresh_issues())

    def _on_postprocess_error(self, novel_id: int, run_id: int, error: str) -> None:
        if self._current_novel_id == novel_id:
            self._current_run_id = run_id
            self.status_label.setText(f"Run {run_id} failed: {error}")
