"""Dashboard widget: novel table, pipeline controls, analytics, and live monitor."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGridLayout,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qasync import asyncSlot
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.config import JDEngineConfig
from src.core.models import ArcSummary, Chapter, RawExtractionTerm
from src.engine.pipeline import TranslationPipeline
from src.ui.bridge import AsyncBridge
from src.ui.dialogs.import_dialog import ImportDialog
from src.ui.models.novel_model import NovelModel
from src.ui.widgets.analytics import AnalyticsOverview
from src.ui.widgets.base import CollapsibleSection, StyledCard

logger = logging.getLogger(__name__)


class _LiveMonitor(StyledCard):
    """Live pipeline translation monitor showing speed, ETA, and recent errors."""

    MAX_ERRORS = 5
    MAX_SUMMARIES = 5
    SPEED_WINDOW = 5  # last N chapters for rolling speed

    def __init__(self, parent: QWidget | None = None):
        super().__init__("Live Translation", parent)
        self._chapter_times: deque[float] = deque(maxlen=self.SPEED_WINDOW)
        self._errors: deque[str] = deque(maxlen=self.MAX_ERRORS)
        self._summaries: deque[str] = deque(maxlen=self.MAX_SUMMARIES)
        self._total = 0
        self._completed = 0

        row = QHBoxLayout()
        row.setSpacing(24)

        self._current_label = self._metric("Current Chapter", "—")
        row.addWidget(self._current_label)

        self._speed_label = self._metric("Speed", "—")
        row.addWidget(self._speed_label)

        self._eta_label = self._metric("ETA", "—")
        row.addWidget(self._eta_label)

        self._cost_label = self._metric("Live Cost", "—")
        row.addWidget(self._cost_label)

        row.addStretch(1)
        self.content_layout.addLayout(row)

        self._errors_section = CollapsibleSection("Recent Errors", expanded=False, parent=self)
        self._errors_text = QLabel("No errors")
        self._errors_text.setObjectName("secondary")
        self._errors_text.setWordWrap(True)
        self._errors_section.content_layout.addWidget(self._errors_text)
        self.content_layout.addWidget(self._errors_section)

        self._summaries_section = CollapsibleSection("Recent Summaries", expanded=False, parent=self)
        self._summaries_text = QLabel("No chapter summaries")
        self._summaries_text.setObjectName("secondary")
        self._summaries_text.setWordWrap(True)
        self._summaries_section.content_layout.addWidget(self._summaries_text)
        self.content_layout.addWidget(self._summaries_section)

        self.setVisible(False)

    def _metric(self, label: str, value: str) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)

        lbl = QLabel(label)
        lbl.setObjectName("secondary")
        f = lbl.font()
        f.setPixelSize(11)
        lbl.setFont(f)

        val = QLabel(value)
        f2 = val.font()
        f2.setPixelSize(16)
        f2.setWeight(QFont.Weight.DemiBold)
        val.setFont(f2)

        layout.addWidget(lbl)
        layout.addWidget(val)

        w._val_label = val  # type: ignore[attr-defined]
        return w

    def on_pipeline_start(self) -> None:
        self._chapter_times.clear()
        self._errors.clear()
        self._summaries.clear()
        self._total = 0
        self._completed = 0
        self._errors_text.setText("No errors")
        self._summaries_text.setText("No chapter summaries")
        self._summaries_section.set_title("Recent Summaries")
        self.setVisible(True)

    def on_pipeline_stop(self) -> None:
        self.setVisible(False)

    def on_progress(self, completed: int, total: int, pct: float) -> None:
        self._total = total
        self._completed = completed

        # Update current
        self._current_label._val_label.setText(f"Ch. {completed}/{total}")  # type: ignore[attr-defined]

    def on_chapter_done(self, chapter_num: int, summary: str) -> None:
        now = time.monotonic()
        self._chapter_times.append(now)

        # Rolling speed
        if len(self._chapter_times) >= 2:
            window = list(self._chapter_times)
            elapsed = window[-1] - window[0]
            chapters_in_window = len(window) - 1
            if elapsed > 0:
                speed = chapters_in_window / (elapsed / 60)
                self._speed_label._val_label.setText(f"{speed:.1f} ch/min")  # type: ignore[attr-defined]

                # ETA
                remaining = self._total - self._completed
                if remaining > 0 and speed > 0:
                    eta_min = remaining / speed
                    if eta_min >= 60:
                        self._eta_label._val_label.setText(f"{eta_min / 60:.1f}h")  # type: ignore[attr-defined]
                    else:
                        self._eta_label._val_label.setText(f"{eta_min:.0f}m")  # type: ignore[attr-defined]
                else:
                    self._eta_label._val_label.setText("—")  # type: ignore[attr-defined]

        cleaned_summary = self._normalize_summary(summary)
        if cleaned_summary:
            self._summaries.appendleft(f"Ch.{chapter_num}: {cleaned_summary}")
            self._summaries_text.setText("\n\n".join(self._summaries))
            self._summaries_section.set_title(f"Recent Summaries ({len(self._summaries)})")
            if not self._summaries_section.expanded:
                self._summaries_section.set_expanded(True)

    def on_cost_update(self, cost_usd: float) -> None:
        self._cost_label._val_label.setText(f"${cost_usd:.4f}")  # type: ignore[attr-defined]

    def on_error(self, chapter_num: int, error: str) -> None:
        self._errors.append(f"Ch.{chapter_num}: {error[:100]}")
        self._errors_text.setText("\n".join(self._errors))
        self._errors_section.set_title(f"Recent Errors ({len(self._errors)})")
        if not self._errors_section.expanded:
            self._errors_section.set_expanded(True)

    @staticmethod
    def _normalize_summary(summary: str) -> str:
        text = " ".join((summary or "").split()).strip()
        if not text:
            return ""
        if len(text) > 240:
            return f"{text[:239].rstrip()}…"
        return text


class DashboardWidget(QWidget):
    """Main dashboard for imports, pipeline control, analytics, and live monitor."""

    STAGE1_PREVIEW_LIMIT = 200
    SUMMARY_PREVIEW_LIMIT = 30
    ARC_PREVIEW_LIMIT = 20

    novel_selected = Signal(int)
    postprocess_requested = Signal(int)
    postprocess_prepare_requested = Signal(int)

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

        self._pipelines: dict[int, TranslationPipeline] = {}
        self._tasks: dict[int, asyncio.Task] = {}
        self._extract_tasks: dict[int, asyncio.Task] = {}
        self._summary_tasks: dict[int, asyncio.Task] = {}
        self._arc_tasks: dict[int, asyncio.Task] = {}
        self._live_novel_id: int | None = None
        self._active_novel_id: int | None = None
        self._accumulated_cost: float = 0.0

        self.model = NovelModel(session_factory, bridge, self)

        main_layout = QVBoxLayout(self)

        # --- Analytics overview (shows for selected novel) ---
        self.analytics = AnalyticsOverview(session_factory, bridge, self)
        main_layout.addWidget(self.analytics)

        # --- Live pipeline monitor ---
        self.live_monitor = _LiveMonitor(self)
        main_layout.addWidget(self.live_monitor)

        # --- Stage-1 extraction preview ---
        self._stage1_section = CollapsibleSection("Stage-1 Raw Terms", expanded=False, parent=self)
        self._stage1_info = QLabel("Select a novel to view Stage-1 glossary scan output.")
        self._stage1_info.setObjectName("secondary")
        self._stage1_table = QTableWidget(0, 4, self)
        self._stage1_table.setHorizontalHeaderLabels(
            ["Chapter", "Source Term", "Context (ZH)", "Extractor"]
        )
        self._stage1_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._stage1_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._stage1_table.setAlternatingRowColors(True)
        self._stage1_table.setWordWrap(False)
        self._stage1_table.verticalHeader().setVisible(False)
        self._stage1_table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        stage1_header = self._stage1_table.horizontalHeader()
        stage1_header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        stage1_header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        stage1_header.setSectionResizeMode(2, QHeaderView.Stretch)
        stage1_header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self._stage1_section.content_layout.addWidget(self._stage1_info)
        self._stage1_section.content_layout.addWidget(self._stage1_table)
        main_layout.addWidget(self._stage1_section)

        # --- Chapter summaries preview ---
        self._summary_section = CollapsibleSection("Chapter Summaries", expanded=False, parent=self)
        self._summary_info = QLabel("Select a novel to view chapter summaries.")
        self._summary_info.setObjectName("secondary")
        self._summary_table = QTableWidget(0, 2, self)
        self._summary_table.setHorizontalHeaderLabels(["Chapter", "Summary"])
        self._summary_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._summary_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._summary_table.setAlternatingRowColors(True)
        self._summary_table.setWordWrap(True)
        self._summary_table.verticalHeader().setVisible(False)
        self._summary_table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        summary_header = self._summary_table.horizontalHeader()
        summary_header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        summary_header.setSectionResizeMode(1, QHeaderView.Stretch)
        self._summary_section.content_layout.addWidget(self._summary_info)
        self._summary_section.content_layout.addWidget(self._summary_table)
        main_layout.addWidget(self._summary_section)

        # --- Arc summaries preview ---
        self._arc_section = CollapsibleSection("Arc Summaries", expanded=False, parent=self)
        self._arc_info = QLabel("Select a novel to view arc summaries.")
        self._arc_info.setObjectName("secondary")
        self._arc_table = QTableWidget(0, 2, self)
        self._arc_table.setHorizontalHeaderLabels(["Up To Chapter", "Arc Summary"])
        self._arc_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._arc_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._arc_table.setAlternatingRowColors(True)
        self._arc_table.setWordWrap(True)
        self._arc_table.verticalHeader().setVisible(False)
        self._arc_table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        arc_header = self._arc_table.horizontalHeader()
        arc_header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        arc_header.setSectionResizeMode(1, QHeaderView.Stretch)
        self._arc_section.content_layout.addWidget(self._arc_info)
        self._arc_section.content_layout.addWidget(self._arc_table)
        main_layout.addWidget(self._arc_section)

        # --- Novel table ---
        top_row = QHBoxLayout()
        self.import_btn = QPushButton("Import Novel")
        self.import_btn.clicked.connect(self._open_import_dialog)
        top_row.addWidget(self.import_btn)
        top_row.addStretch(1)
        main_layout.addLayout(top_row)

        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QTableView.SelectRows)
        self.table.setSelectionMode(QTableView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(False)
        self.table.doubleClicked.connect(self._on_table_double_click)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.selectionModel().selectionChanged.connect(self._on_table_selection_changed)
        main_layout.addWidget(self.table, stretch=1)

        # --- Control row (4-phase workflow) ---
        phase_row = QHBoxLayout()
        run_row = QHBoxLayout()
        self.extract_s1_btn = QPushButton("Phase 1A: Scan Terms")
        self.extract_s2_btn = QPushButton("Phase 1B: Refine Terms")
        self.pre_summary_btn = QPushButton("Phase 2: Pre-Summarize")
        self.pre_arc_btn = QPushButton("Phase 3: Generate Arcs")
        self.start_btn = QPushButton("Phase 4: Translate")
        self.start_btn.setObjectName("primary")
        self.stop_btn = QPushButton("Stop")
        self.pause_btn = QPushButton("Pause")
        self.resume_btn = QPushButton("Resume")
        self.export_btn = QPushButton("Export")
        self.postprocess_btn = QPushButton("Postprocess")
        self.prepare_btn = QPushButton("One-Click Prepare")
        self.prepare_btn.setVisible(bool(self._config.postprocess.one_click_enabled))

        self.extract_s1_btn.clicked.connect(self.extract_stage1_selected)
        self.extract_s2_btn.clicked.connect(self.extract_stage2_selected)
        self.pre_summary_btn.clicked.connect(self.pre_summarize_selected)
        self.pre_arc_btn.clicked.connect(self.pre_generate_arc_selected)
        self.start_btn.clicked.connect(self.start_selected)
        self.stop_btn.clicked.connect(self.stop_selected)
        self.pause_btn.clicked.connect(self.pause_selected)
        self.resume_btn.clicked.connect(self.resume_selected)
        self.export_btn.clicked.connect(self.export_selected)
        self.postprocess_btn.clicked.connect(self.open_postprocess_selected)
        self.prepare_btn.clicked.connect(self.prepare_selected_postprocess)

        phase_row.addWidget(self.extract_s1_btn)
        phase_row.addWidget(self.extract_s2_btn)
        phase_row.addWidget(self.pre_summary_btn)
        phase_row.addWidget(self.pre_arc_btn)
        phase_row.addWidget(self.start_btn)
        phase_row.addStretch(1)

        run_row.addWidget(self.stop_btn)
        run_row.addWidget(self.pause_btn)
        run_row.addWidget(self.resume_btn)
        run_row.addWidget(self.export_btn)
        run_row.addWidget(self.postprocess_btn)
        run_row.addWidget(self.prepare_btn)
        run_row.addStretch(1)

        main_layout.addLayout(phase_row)
        main_layout.addLayout(run_row)

        # --- Per-phase status ---
        self._phase_card = StyledCard("4-Phase Status", self)
        phase_layout = QGridLayout()
        phase_layout.setContentsMargins(0, 0, 0, 0)
        phase_layout.setHorizontalSpacing(12)
        phase_layout.setVerticalSpacing(4)

        self.phase1_status = QLabel("Phase 1 (Glossary): idle")
        self.phase2_status = QLabel("Phase 2 (Chapter Summaries): idle")
        self.phase3_status = QLabel("Phase 3 (Arc Summaries): idle")
        self.phase4_status = QLabel("Phase 4 (Translation): idle")
        for label in (
            self.phase1_status,
            self.phase2_status,
            self.phase3_status,
            self.phase4_status,
        ):
            label.setObjectName("secondary")

        phase_layout.addWidget(self.phase1_status, 0, 0)
        phase_layout.addWidget(self.phase2_status, 0, 1)
        phase_layout.addWidget(self.phase3_status, 1, 0)
        phase_layout.addWidget(self.phase4_status, 1, 1)
        self._phase_card.content_layout.addLayout(phase_layout)
        main_layout.addWidget(self._phase_card)

        # --- Status row ---
        status_row = QHBoxLayout()
        self.status_label = QLabel("Idle")
        self.status_label.setObjectName("secondary")
        status_row.addWidget(self.status_label, stretch=1)
        main_layout.addLayout(status_row)

        # --- Wire bridge ---
        bridge.extraction_progress.connect(self._on_extraction_progress)
        bridge.extraction_stage1_progress.connect(self._on_extraction_stage1_progress)
        bridge.extraction_stage2_progress.connect(self._on_extraction_stage2_progress)
        bridge.summary_progress.connect(self._on_summary_progress)
        bridge.arc_summary_progress.connect(self._on_arc_summary_progress)
        bridge.pipeline_progress.connect(self._on_pipeline_progress)
        bridge.pipeline_error.connect(self._on_pipeline_error)
        bridge.pipeline_paused.connect(self._on_pipeline_paused)
        bridge.pipeline_complete.connect(self._on_pipeline_complete)
        bridge.novel_added.connect(self._on_novel_added)
        bridge.chapter_translated.connect(self._on_chapter_translated)

        asyncio.create_task(self.model.refresh())

    def set_novel(self, novel_id: int | None) -> None:
        """Called by main window when AppState novel changes."""
        self._active_novel_id = novel_id
        self.analytics.set_novel(novel_id)
        if novel_id is None:
            self.phase1_status.setText("Phase 1 (Glossary): idle")
            self.phase2_status.setText("Phase 2 (Chapter Summaries): idle")
            self.phase3_status.setText("Phase 3 (Arc Summaries): idle")
            self.phase4_status.setText("Phase 4 (Translation): idle")
        asyncio.create_task(self._refresh_stage1_preview(novel_id))
        asyncio.create_task(self._refresh_summary_previews(novel_id))

    def set_dark_mode(self, is_dark: bool) -> None:
        self.analytics.set_dark_mode(is_dark)

    def _selected_novel_id(self) -> int | None:
        index = self.table.currentIndex()
        if not index.isValid():
            return None
        return self.model.novel_id_at(index.row())

    @staticmethod
    def _is_task_running(task_map: dict[int, asyncio.Task], novel_id: int) -> bool:
        task = task_map.get(novel_id)
        return bool(task and not task.done())

    def _has_running_work(self, novel_id: int) -> bool:
        return any(
            self._is_task_running(task_map, novel_id)
            for task_map in (
                self._tasks,
                self._extract_tasks,
                self._summary_tasks,
                self._arc_tasks,
            )
        )

    def _open_import_dialog(self) -> None:
        dialog = ImportDialog(self._session_factory, self)
        dialog.imported.connect(self._on_imported)
        dialog.exec()

    def _on_imported(self, novel_id: int) -> None:
        self.status_label.setText(f"Imported novel {novel_id}")
        asyncio.create_task(self.model.refresh())

    def _on_table_double_click(self, *_args) -> None:
        novel_id = self._selected_novel_id()
        if novel_id is not None:
            self._active_novel_id = novel_id
            asyncio.create_task(self._refresh_stage1_preview(novel_id))
            self.novel_selected.emit(novel_id)

    def _on_table_selection_changed(self, *_args) -> None:
        novel_id = self._selected_novel_id()
        if novel_id is None:
            return
        self._active_novel_id = novel_id
        asyncio.create_task(self._refresh_stage1_preview(novel_id))

    def _start_pipeline_task(self, novel_id: int, pipeline: TranslationPipeline) -> None:
        if novel_id in self._tasks and not self._tasks[novel_id].done():
            return

        self._live_novel_id = novel_id
        self._accumulated_cost = 0.0
        self.phase4_status.setText("Phase 4 (Translation): running")
        self.live_monitor.on_pipeline_start()
        self.live_monitor.on_cost_update(0.0)
        asyncio.create_task(self._sync_live_cost(novel_id))

        task = asyncio.create_task(self._run_pipeline(novel_id, pipeline))
        self._tasks[novel_id] = task

    async def _run_pipeline(self, novel_id: int, pipeline: TranslationPipeline) -> None:
        try:
            await pipeline.translate_novel(novel_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Pipeline run failed for novel %s", novel_id)
            self.phase4_status.setText("Phase 4 (Translation): error")
            self.status_label.setText(f"Pipeline failed for novel {novel_id}")
        finally:
            self._tasks.pop(novel_id, None)
            if self._live_novel_id == novel_id:
                self.live_monitor.on_pipeline_stop()
                self._live_novel_id = None
            await self.model.refresh()

    @asyncSlot()
    async def start_selected(self) -> None:
        novel_id = self._selected_novel_id()
        if novel_id is None:
            QMessageBox.information(self, "No Selection", "Select a novel first.")
            return

        if self._has_running_work(novel_id):
            self.status_label.setText(f"Novel {novel_id} already has an active phase task")
            return

        pipeline = self._pipelines.get(novel_id)
        if pipeline is None:
            pipeline = TranslationPipeline(self._config, self._session_factory)
            self._pipelines[novel_id] = pipeline

        pipeline.reset_shutdown()
        self._start_pipeline_task(novel_id, pipeline)
        self.status_label.setText(f"Phase 4 started for novel {novel_id}")

    @asyncSlot()
    async def stop_selected(self) -> None:
        """Stop active work for selected novel (graceful stop request)."""
        novel_id = self._selected_novel_id()
        if novel_id is None:
            return

        pipeline = self._pipelines.get(novel_id)
        if not pipeline and not self._has_running_work(novel_id):
            self.status_label.setText(f"No active phase for novel {novel_id}")
            return

        if pipeline:
            pipeline.request_shutdown()

        if self._is_task_running(self._tasks, novel_id):
            self.phase4_status.setText("Phase 4 (Translation): stop requested")
        elif self._is_task_running(self._summary_tasks, novel_id):
            self.phase2_status.setText("Phase 2 (Chapter Summaries): stop requested")
        elif self._is_task_running(self._arc_tasks, novel_id):
            self.phase3_status.setText("Phase 3 (Arc Summaries): stop requested")
        elif self._is_task_running(self._extract_tasks, novel_id):
            self.phase1_status.setText("Phase 1 (Glossary): stop requested")

        self.status_label.setText(f"Stop requested for novel {novel_id}")

    @asyncSlot()
    async def pause_selected(self) -> None:
        novel_id = self._selected_novel_id()
        if novel_id is None:
            return

        pipeline = self._pipelines.get(novel_id)
        if not pipeline:
            self.status_label.setText(f"No active pipeline for novel {novel_id}")
            return

        pipeline.request_shutdown()
        if self._is_task_running(self._tasks, novel_id):
            self.phase4_status.setText("Phase 4 (Translation): pause requested")
        elif self._is_task_running(self._summary_tasks, novel_id):
            self.phase2_status.setText("Phase 2 (Chapter Summaries): pause requested")
        elif self._is_task_running(self._arc_tasks, novel_id):
            self.phase3_status.setText("Phase 3 (Arc Summaries): pause requested")
        elif self._is_task_running(self._extract_tasks, novel_id):
            self.phase1_status.setText("Phase 1 (Glossary): pause requested")
        self.status_label.setText(f"Pause requested for novel {novel_id}")

    @asyncSlot()
    async def resume_selected(self) -> None:
        novel_id = self._selected_novel_id()
        if novel_id is None:
            return

        if self._has_running_work(novel_id):
            self.status_label.setText(f"Novel {novel_id} already has an active phase task")
            return

        if "paused" in self.phase2_status.text().lower():
            await self.pre_summarize_selected()
            return
        if "paused" in self.phase3_status.text().lower():
            await self.pre_generate_arc_selected()
            return

        pipeline = self._pipelines.get(novel_id)
        if pipeline is None:
            pipeline = TranslationPipeline(self._config, self._session_factory)
            self._pipelines[novel_id] = pipeline

        pipeline.reset_shutdown()
        self._start_pipeline_task(novel_id, pipeline)
        self.status_label.setText(f"Phase 4 resumed for novel {novel_id}")

    @asyncSlot()
    async def export_selected(self) -> None:
        novel_id = self._selected_novel_id()
        if novel_id is None:
            return

        from src.ui.dialogs.export_dialog import ExportDialog

        dialog = ExportDialog(
            novel_id=novel_id,
            session_factory=self._session_factory,
            default_dir=self._config.output.directory,
            parent=self,
        )
        dialog.exported.connect(lambda path: self.status_label.setText(f"Exported to {path}"))
        dialog.exec()

    @asyncSlot()
    async def open_postprocess_selected(self) -> None:
        novel_id = self._selected_novel_id()
        if novel_id is None:
            return
        self.postprocess_requested.emit(novel_id)

    @asyncSlot()
    async def prepare_selected_postprocess(self) -> None:
        novel_id = self._selected_novel_id()
        if novel_id is None:
            return
        self.postprocess_prepare_requested.emit(novel_id)
        self.status_label.setText(f"Postprocess prepare requested for novel {novel_id}")

    def _get_or_create_pipeline(self, novel_id: int) -> TranslationPipeline:
        pipeline = self._pipelines.get(novel_id)
        if pipeline is None:
            pipeline = TranslationPipeline(self._config, self._session_factory)
            self._pipelines[novel_id] = pipeline
        return pipeline

    def _can_start_extraction(self, novel_id: int) -> bool:
        if novel_id in self._extract_tasks and not self._extract_tasks[novel_id].done():
            self.status_label.setText(f"Novel {novel_id} extraction already running")
            return False
        if novel_id in self._summary_tasks and not self._summary_tasks[novel_id].done():
            self.status_label.setText(f"Novel {novel_id} phase-2 summarization is running")
            return False
        if novel_id in self._arc_tasks and not self._arc_tasks[novel_id].done():
            self.status_label.setText(f"Novel {novel_id} phase-3 arc generation is running")
            return False
        if novel_id in self._tasks and not self._tasks[novel_id].done():
            self.status_label.setText(f"Novel {novel_id} translation is running")
            return False
        return True

    @asyncSlot()
    async def extract_stage1_selected(self) -> None:
        novel_id = self._selected_novel_id()
        if novel_id is None:
            QMessageBox.information(self, "No Selection", "Select a novel first.")
            return
        if not self._can_start_extraction(novel_id):
            return

        pipeline = self._get_or_create_pipeline(novel_id)
        pipeline.reset_shutdown()
        self.extract_s1_btn.setEnabled(False)
        self.phase1_status.setText("Phase 1 (Glossary): stage-1 running")
        self.status_label.setText(f"Stage-1 scanning terms for novel {novel_id}...")
        task = asyncio.create_task(self._run_stage1(novel_id, pipeline))
        self._extract_tasks[novel_id] = task

    async def _run_stage1(self, novel_id: int, pipeline: TranslationPipeline) -> None:
        try:
            new_count = await pipeline.extract_stage1(novel_id)
            self.phase1_status.setText("Phase 1 (Glossary): stage-1 complete")
            self.status_label.setText(
                f"Stage-1 complete for novel {novel_id}: {new_count} raw terms"
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Stage-1 scan failed for novel %s", novel_id)
            self.phase1_status.setText("Phase 1 (Glossary): stage-1 error")
            self.status_label.setText(f"Stage-1 scan failed for novel {novel_id}")
        finally:
            self._extract_tasks.pop(novel_id, None)
            self.extract_s1_btn.setEnabled(True)
            await self.model.refresh()
            if self._active_novel_id == novel_id:
                await self._refresh_stage1_preview(novel_id)

    @asyncSlot()
    async def extract_stage2_selected(self) -> None:
        novel_id = self._selected_novel_id()
        if novel_id is None:
            QMessageBox.information(self, "No Selection", "Select a novel first.")
            return
        if not self._can_start_extraction(novel_id):
            return

        pipeline = self._get_or_create_pipeline(novel_id)
        pipeline.reset_shutdown()
        self.extract_s2_btn.setEnabled(False)
        self.phase1_status.setText("Phase 1 (Glossary): stage-2 running")
        self.status_label.setText(f"Stage-2 refining terms for novel {novel_id}...")
        task = asyncio.create_task(self._run_stage2(novel_id, pipeline))
        self._extract_tasks[novel_id] = task

    async def _run_stage2(self, novel_id: int, pipeline: TranslationPipeline) -> None:
        try:
            refined = await pipeline.extract_stage2(novel_id)
            self.phase1_status.setText("Phase 1 (Glossary): complete")
            self.status_label.setText(
                f"Stage-2 complete for novel {novel_id}: {len(refined)} terms"
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Stage-2 refinement failed for novel %s", novel_id)
            self.phase1_status.setText("Phase 1 (Glossary): stage-2 error")
            self.status_label.setText(f"Stage-2 refinement failed for novel {novel_id}")
        finally:
            self._extract_tasks.pop(novel_id, None)
            self.extract_s2_btn.setEnabled(True)
            await self.model.refresh()
            if self._active_novel_id == novel_id:
                await self._refresh_stage1_preview(novel_id)

    @asyncSlot()
    async def pre_summarize_selected(self) -> None:
        novel_id = self._selected_novel_id()
        if novel_id is None:
            QMessageBox.information(self, "No Selection", "Select a novel first.")
            return
        if self._has_running_work(novel_id):
            self.status_label.setText(f"Novel {novel_id} already has an active phase task")
            return

        pipeline = self._get_or_create_pipeline(novel_id)
        pipeline.reset_shutdown()
        self.pre_summary_btn.setEnabled(False)
        self.phase2_status.setText("Phase 2 (Chapter Summaries): running")
        self.status_label.setText(f"Phase 2 pre-summarizing novel {novel_id}...")
        task = asyncio.create_task(self._run_pre_summarize(novel_id, pipeline))
        self._summary_tasks[novel_id] = task

    async def _run_pre_summarize(self, novel_id: int, pipeline: TranslationPipeline) -> None:
        try:
            total_with_summaries = await pipeline.pre_summarize(novel_id)
            if pipeline._shutdown.is_set():
                self.phase2_status.setText("Phase 2 (Chapter Summaries): paused")
                self.status_label.setText(f"Phase 2 paused for novel {novel_id}")
            else:
                self.phase2_status.setText("Phase 2 (Chapter Summaries): complete")
                self.status_label.setText(
                    f"Phase 2 complete for novel {novel_id}: {total_with_summaries} summaries available"
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Phase-2 pre-summarize failed for novel %s", novel_id)
            self.phase2_status.setText("Phase 2 (Chapter Summaries): error")
            self.status_label.setText(f"Phase 2 failed for novel {novel_id}")
        finally:
            self._summary_tasks.pop(novel_id, None)
            self.pre_summary_btn.setEnabled(True)
            await self.model.refresh()
            if self._active_novel_id == novel_id:
                await self._refresh_summary_previews(novel_id)

    @asyncSlot()
    async def pre_generate_arc_selected(self) -> None:
        novel_id = self._selected_novel_id()
        if novel_id is None:
            QMessageBox.information(self, "No Selection", "Select a novel first.")
            return
        if self._has_running_work(novel_id):
            self.status_label.setText(f"Novel {novel_id} already has an active phase task")
            return

        pipeline = self._get_or_create_pipeline(novel_id)
        pipeline.reset_shutdown()
        self.pre_arc_btn.setEnabled(False)
        self.phase3_status.setText("Phase 3 (Arc Summaries): running")
        self.status_label.setText(f"Phase 3 generating arc summaries for novel {novel_id}...")
        task = asyncio.create_task(self._run_pre_generate_arc(novel_id, pipeline))
        self._arc_tasks[novel_id] = task

    async def _run_pre_generate_arc(self, novel_id: int, pipeline: TranslationPipeline) -> None:
        try:
            snapshot_count = await pipeline.pre_generate_arc_summaries(novel_id)
            if pipeline._shutdown.is_set():
                self.phase3_status.setText("Phase 3 (Arc Summaries): paused")
                self.status_label.setText(f"Phase 3 paused for novel {novel_id}")
            else:
                self.phase3_status.setText("Phase 3 (Arc Summaries): complete")
                self.status_label.setText(
                    f"Phase 3 complete for novel {novel_id}: {snapshot_count} arc snapshots"
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Phase-3 arc pre-generation failed for novel %s", novel_id)
            self.phase3_status.setText("Phase 3 (Arc Summaries): error")
            self.status_label.setText(f"Phase 3 failed for novel {novel_id}")
        finally:
            self._arc_tasks.pop(novel_id, None)
            self.pre_arc_btn.setEnabled(True)
            await self.model.refresh()
            if self._active_novel_id == novel_id:
                await self._refresh_summary_previews(novel_id)

    # --- Bridge event handlers ---

    def _on_extraction_progress(self, novel_id: int, chunk: int, total_chunks: int) -> None:
        selected = self._selected_novel_id()
        self.phase1_status.setText(f"Phase 1 (Glossary): extraction chunk {chunk}/{total_chunks}")
        if selected == novel_id:
            self.status_label.setText(
                f"Novel {novel_id}: extracting glossary {chunk}/{total_chunks}"
            )

    def _on_extraction_stage1_progress(self, novel_id: int, scanned: int, total: int) -> None:
        selected = self._selected_novel_id()
        self.phase1_status.setText(f"Phase 1 (Glossary): stage-1 {scanned}/{total}")
        if selected == novel_id:
            self.status_label.setText(
                f"Novel {novel_id}: stage-1 scan {scanned}/{total} chapters"
            )
        if scanned == total and total > 0 and self._active_novel_id == novel_id:
            asyncio.create_task(self._refresh_stage1_preview(novel_id))

    def _on_extraction_stage2_progress(self, novel_id: int, refined: int, total: int) -> None:
        selected = self._selected_novel_id()
        self.phase1_status.setText(f"Phase 1 (Glossary): stage-2 {refined}/{total}")
        if selected == novel_id:
            self.status_label.setText(
                f"Novel {novel_id}: stage-2 refine {refined}/{total} terms"
            )

    def _on_summary_progress(self, novel_id: int, completed: int, total: int, pct: float) -> None:
        selected = self._selected_novel_id()
        self.phase2_status.setText(
            f"Phase 2 (Chapter Summaries): {completed}/{total} ({pct * 100:.0f}%)"
        )
        if selected == novel_id:
            self.status_label.setText(
                f"Novel {novel_id}: phase-2 summarize {completed}/{total} ({pct * 100:.0f}%)"
            )
        if self._active_novel_id == novel_id and (completed == total or completed % 10 == 0):
            asyncio.create_task(self._refresh_summary_previews(novel_id))

    def _on_arc_summary_progress(self, novel_id: int, completed: int, total: int) -> None:
        selected = self._selected_novel_id()
        pct = (completed / total * 100.0) if total > 0 else 0.0
        self.phase3_status.setText(
            f"Phase 3 (Arc Summaries): {completed}/{total} ({pct:.0f}%)"
        )
        if selected == novel_id:
            self.status_label.setText(
                f"Novel {novel_id}: phase-3 arc summaries {completed}/{total} ({pct:.0f}%)"
            )
        if self._active_novel_id == novel_id:
            asyncio.create_task(self._refresh_summary_previews(novel_id))

    def _on_pipeline_progress(self, novel_id: int, completed: int, total: int, pct: float) -> None:
        selected = self._selected_novel_id()
        self.phase4_status.setText(f"Phase 4 (Translation): {completed}/{total} ({pct * 100:.0f}%)")
        if selected == novel_id:
            self.status_label.setText(f"Novel {novel_id}: {completed}/{total} ({pct * 100:.0f}%)")

        if self._live_novel_id == novel_id:
            self.live_monitor.on_progress(completed, total, pct)

    def _on_chapter_translated(self, novel_id: int, chapter_num: int, summary: str) -> None:
        if self._live_novel_id == novel_id:
            self.live_monitor.on_chapter_done(chapter_num, summary)
            asyncio.create_task(self._sync_live_cost(novel_id))

    async def _sync_live_cost(self, novel_id: int) -> None:
        """Refresh cumulative translated cost shown in the live monitor."""
        if self._live_novel_id != novel_id:
            return
        try:
            async with self._session_factory() as session:
                result = await session.execute(
                    select(func.coalesce(func.sum(Chapter.translation_cost_usd), 0.0))
                    .where(Chapter.novel_id == novel_id)
                )
                total_cost = float(result.scalar() or 0.0)
        except Exception:
            logger.exception("Failed to refresh live cost for novel %s", novel_id)
            return

        if self._live_novel_id == novel_id:
            self._accumulated_cost = total_cost
            self.live_monitor.on_cost_update(total_cost)

    def _on_pipeline_error(self, novel_id: int, chapter_num: int, error: str) -> None:
        selected = self._selected_novel_id()
        self.phase4_status.setText("Phase 4 (Translation): error")
        if selected == novel_id:
            self.status_label.setText(f"Error ch{chapter_num}: {error}")

        if self._live_novel_id == novel_id:
            self.live_monitor.on_error(chapter_num, error)

    def _on_pipeline_complete(self, novel_id: int) -> None:
        asyncio.create_task(self.model.refresh())
        selected = self._selected_novel_id()
        self.phase4_status.setText("Phase 4 (Translation): complete")
        if selected == novel_id:
            self.status_label.setText(f"Novel {novel_id} complete")

        if self._live_novel_id == novel_id:
            self.live_monitor.on_pipeline_stop()
            self._live_novel_id = None

    def _on_pipeline_paused(self, novel_id: int) -> None:
        asyncio.create_task(self.model.refresh())
        selected = self._selected_novel_id()
        self.phase4_status.setText("Phase 4 (Translation): paused")
        if selected == novel_id:
            self.status_label.setText(f"Novel {novel_id} paused")

        if self._live_novel_id == novel_id:
            self.live_monitor.on_pipeline_stop()
            self._live_novel_id = None

    def _on_novel_added(self, _novel_id: int) -> None:
        asyncio.create_task(self.model.refresh())
        asyncio.create_task(self._refresh_stage1_preview(self._active_novel_id))
        asyncio.create_task(self._refresh_summary_previews(self._active_novel_id))

    async def _refresh_stage1_preview(self, novel_id: int | None) -> None:
        if novel_id is None:
            self._set_stage1_rows([], total=0, novel_id=None)
            return

        try:
            async with self._session_factory() as session:
                total_result = await session.execute(
                    select(func.count()).select_from(RawExtractionTerm).where(
                        RawExtractionTerm.novel_id == novel_id
                    )
                )
                total_terms = int(total_result.scalar() or 0)
                rows_result = await session.execute(
                    select(
                        RawExtractionTerm.chapter_number,
                        RawExtractionTerm.source_term,
                        RawExtractionTerm.context_zh,
                        RawExtractionTerm.extraction_provider,
                        RawExtractionTerm.extraction_model,
                    )
                    .where(RawExtractionTerm.novel_id == novel_id)
                    .order_by(
                        RawExtractionTerm.chapter_number.asc(),
                        RawExtractionTerm.id.asc(),
                    )
                    .limit(self.STAGE1_PREVIEW_LIMIT)
                )
                rows = list(rows_result.all())
        except Exception:
            logger.exception("Failed to refresh Stage-1 preview for novel %s", novel_id)
            return

        self._set_stage1_rows(rows, total=total_terms, novel_id=novel_id)

    async def _refresh_summary_previews(self, novel_id: int | None) -> None:
        if novel_id is None:
            self._set_chapter_summary_rows([], total=0, novel_id=None)
            self._set_arc_summary_rows([], total=0, novel_id=None)
            return

        try:
            async with self._session_factory() as session:
                chapter_total_result = await session.execute(
                    select(func.count())
                    .select_from(Chapter)
                    .where(
                        Chapter.novel_id == novel_id,
                        Chapter.summary != "",
                        Chapter.summary.isnot(None),
                    )
                )
                chapter_total = int(chapter_total_result.scalar() or 0)
                chapter_rows_result = await session.execute(
                    select(Chapter.chapter_number, Chapter.summary)
                    .where(
                        Chapter.novel_id == novel_id,
                        Chapter.summary != "",
                        Chapter.summary.isnot(None),
                    )
                    .order_by(Chapter.chapter_number.desc())
                    .limit(self.SUMMARY_PREVIEW_LIMIT)
                )
                chapter_rows = list(reversed(chapter_rows_result.all()))

                arc_total_result = await session.execute(
                    select(func.count())
                    .select_from(ArcSummary)
                    .where(
                        ArcSummary.novel_id == novel_id,
                        ArcSummary.summary != "",
                    )
                )
                arc_total = int(arc_total_result.scalar() or 0)
                arc_rows_result = await session.execute(
                    select(ArcSummary.up_to_chapter, ArcSummary.summary)
                    .where(
                        ArcSummary.novel_id == novel_id,
                        ArcSummary.summary != "",
                    )
                    .order_by(ArcSummary.up_to_chapter.desc())
                    .limit(self.ARC_PREVIEW_LIMIT)
                )
                arc_rows = list(reversed(arc_rows_result.all()))
        except Exception:
            logger.exception("Failed to refresh summary previews for novel %s", novel_id)
            return

        self._set_chapter_summary_rows(chapter_rows, total=chapter_total, novel_id=novel_id)
        self._set_arc_summary_rows(arc_rows, total=arc_total, novel_id=novel_id)

    def _set_stage1_rows(
        self,
        rows: list[tuple[int, str, str, str, str]],
        *,
        total: int,
        novel_id: int | None,
    ) -> None:
        self._stage1_table.clearContents()
        self._stage1_table.setRowCount(len(rows))

        for row_idx, (chapter_number, source, context, provider, model) in enumerate(rows):
            extractor = " / ".join([bit for bit in [provider, model] if bit]) or "—"
            values = [
                str(chapter_number or 0),
                source or "",
                context or "",
                extractor,
            ]
            for col_idx, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col_idx == 0:
                    item.setTextAlignment(int(Qt.AlignRight | Qt.AlignVCenter))
                if value:
                    item.setToolTip(value)
                self._stage1_table.setItem(row_idx, col_idx, item)

        if novel_id is None:
            self._stage1_section.set_title("Stage-1 Raw Terms")
            self._stage1_info.setText("Select a novel to view Stage-1 glossary scan output.")
            return

        self._stage1_section.set_title(f"Stage-1 Raw Terms ({total})")
        if total == 0:
            self._stage1_info.setText(f"Novel {novel_id}: no Stage-1 terms yet.")
            return

        shown = len(rows)
        if total > shown:
            self._stage1_info.setText(
                f"Novel {novel_id}: {total} raw terms ({shown} shown; limit {self.STAGE1_PREVIEW_LIMIT})."
            )
        else:
            self._stage1_info.setText(f"Novel {novel_id}: {total} raw terms.")

    def _set_chapter_summary_rows(
        self,
        rows: list[tuple[int, str]],
        *,
        total: int,
        novel_id: int | None,
    ) -> None:
        self._summary_table.clearContents()
        self._summary_table.setRowCount(len(rows))

        for row_idx, (chapter_number, summary) in enumerate(rows):
            values = [str(chapter_number or 0), (summary or "").strip()]
            for col_idx, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col_idx == 0:
                    item.setTextAlignment(int(Qt.AlignRight | Qt.AlignVCenter))
                if value:
                    item.setToolTip(value)
                self._summary_table.setItem(row_idx, col_idx, item)

        if novel_id is None:
            self._summary_section.set_title("Chapter Summaries")
            self._summary_info.setText("Select a novel to view chapter summaries.")
            return

        self._summary_section.set_title(f"Chapter Summaries ({total})")
        if total == 0:
            self._summary_info.setText(f"Novel {novel_id}: no chapter summaries yet.")
            return

        shown = len(rows)
        if total > shown:
            self._summary_info.setText(
                f"Novel {novel_id}: {total} summaries ({shown} shown; limit {self.SUMMARY_PREVIEW_LIMIT})."
            )
        else:
            self._summary_info.setText(f"Novel {novel_id}: {total} summaries.")

    def _set_arc_summary_rows(
        self,
        rows: list[tuple[int, str]],
        *,
        total: int,
        novel_id: int | None,
    ) -> None:
        self._arc_table.clearContents()
        self._arc_table.setRowCount(len(rows))

        for row_idx, (up_to_chapter, summary) in enumerate(rows):
            values = [str(up_to_chapter or 0), (summary or "").strip()]
            for col_idx, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col_idx == 0:
                    item.setTextAlignment(int(Qt.AlignRight | Qt.AlignVCenter))
                if value:
                    item.setToolTip(value)
                self._arc_table.setItem(row_idx, col_idx, item)

        if novel_id is None:
            self._arc_section.set_title("Arc Summaries")
            self._arc_info.setText("Select a novel to view arc summaries.")
            return

        self._arc_section.set_title(f"Arc Summaries ({total})")
        if total == 0:
            self._arc_info.setText(f"Novel {novel_id}: no arc summaries yet.")
            return

        shown = len(rows)
        if total > shown:
            self._arc_info.setText(
                f"Novel {novel_id}: {total} arc summaries ({shown} shown; limit {self.ARC_PREVIEW_LIMIT})."
            )
        else:
            self._arc_info.setText(f"Novel {novel_id}: {total} arc summaries.")

    async def shutdown(self) -> None:
        """Stop/cancel running pipelines before app exit."""
        for pipeline in self._pipelines.values():
            pipeline.request_shutdown()

        tasks = [task for task in self._tasks.values() if not task.done()]
        tasks.extend(task for task in self._extract_tasks.values() if not task.done())
        tasks.extend(task for task in self._summary_tasks.values() if not task.done())
        tasks.extend(task for task in self._arc_tasks.values() if not task.done())
        for task in tasks:
            task.cancel()

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        self._tasks.clear()
        self._extract_tasks.clear()
        self._summary_tasks.clear()
        self._arc_tasks.clear()
