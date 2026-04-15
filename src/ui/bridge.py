"""Qt signal bridge for the async event bus."""

from __future__ import annotations

import logging
from collections.abc import Callable

from PySide6.QtCore import QObject, Signal

from src.core.events import (
    ARC_SUMMARY_PROGRESS,
    CHAPTER_TRANSLATED,
    EXTRACTION_PROGRESS,
    EXTRACTION_STAGE1_PROGRESS,
    EXTRACTION_STAGE2_PROGRESS,
    GLOSSARY_UPDATED,
    NOVEL_ADDED,
    POSTPROCESS_COMPLETE,
    POSTPROCESS_ERROR,
    POSTPROCESS_ISSUES_UPDATED,
    POSTPROCESS_PROGRESS,
    POSTPROCESS_RERUN_RESULT,
    POSTPROCESS_RERUN_STARTED,
    POSTPROCESS_STARTED,
    PIPELINE_COMPLETE,
    PIPELINE_ERROR,
    PIPELINE_PAUSED,
    PIPELINE_PROGRESS,
    SUMMARY_PROGRESS,
    bus,
)

logger = logging.getLogger(__name__)


class AsyncBridge(QObject):
    """Subscribes to EventBus events and re-emits them as Qt signals."""

    chapter_translated = Signal(int, int, str)  # novel_id, chapter_num, summary
    extraction_progress = Signal(int, int, int)  # novel_id, chunk, total_chunks
    extraction_stage1_progress = Signal(int, int, int)  # novel_id, scanned, total
    extraction_stage2_progress = Signal(int, int, int)  # novel_id, refined, total
    summary_progress = Signal(int, int, int, float)  # novel_id, completed, total, pct
    arc_summary_progress = Signal(int, int, int)  # novel_id, completed, total
    glossary_updated = Signal(int, int)  # novel_id, term_count
    pipeline_progress = Signal(int, int, int, float)  # novel_id, completed, total, pct
    pipeline_error = Signal(int, int, str)  # novel_id, chapter_num, error
    pipeline_paused = Signal(int)  # novel_id
    pipeline_complete = Signal(int)  # novel_id
    novel_added = Signal(int)  # novel_id
    postprocess_started = Signal(int, int)  # novel_id, run_id
    postprocess_progress = Signal(int, int, str)  # novel_id, run_id, stage
    postprocess_issues_updated = Signal(int, int, int, int)  # novel_id, run_id, open_count, blocking_count
    postprocess_rerun_started = Signal(int, int, int)  # novel_id, run_id, attempt_id
    postprocess_rerun_result = Signal(int, int, int, str)  # novel_id, run_id, attempt_id, status
    postprocess_complete = Signal(int, int, bool)  # novel_id, run_id, ready_passed
    postprocess_error = Signal(int, int, str)  # novel_id, run_id, error

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._subscriptions: list[tuple[str, Callable[..., None]]] = []

    def connect_bus(self) -> None:
        """Register event handlers on the singleton event bus."""
        if self._subscriptions:
            return

        def _on_chapter_translated(novel_id: int, chapter_num: int, summary: str = "", **_: object) -> None:
            self.chapter_translated.emit(novel_id, chapter_num, summary)

        def _on_extraction_progress(
            novel_id: int, chunk: int = 0, total_chunks: int = 0, **_: object,
        ) -> None:
            self.extraction_progress.emit(novel_id, chunk, total_chunks)

        def _on_extraction_stage1_progress(
            novel_id: int, scanned: int = 0, total: int = 0, **_: object,
        ) -> None:
            self.extraction_stage1_progress.emit(novel_id, scanned, total)

        def _on_extraction_stage2_progress(
            novel_id: int, refined: int = 0, total: int = 0, **_: object,
        ) -> None:
            self.extraction_stage2_progress.emit(novel_id, refined, total)

        def _on_summary_progress(
            novel_id: int,
            completed: int = 0,
            total: int = 0,
            pct: float = 0.0,
            **_: object,
        ) -> None:
            self.summary_progress.emit(novel_id, completed, total, pct)

        def _on_arc_summary_progress(
            novel_id: int,
            completed: int = 0,
            total: int = 0,
            **_: object,
        ) -> None:
            self.arc_summary_progress.emit(novel_id, completed, total)

        def _on_glossary_updated(novel_id: int, term_count: int = 0, **_: object) -> None:
            self.glossary_updated.emit(novel_id, term_count)

        def _on_pipeline_progress(
            novel_id: int,
            completed: int,
            total: int,
            pct: float,
            **_: object,
        ) -> None:
            self.pipeline_progress.emit(novel_id, completed, total, pct)

        def _on_pipeline_error(novel_id: int, chapter_num: int = 0, error: str = "", **_: object) -> None:
            self.pipeline_error.emit(novel_id, chapter_num, error)

        def _on_pipeline_paused(novel_id: int, **_: object) -> None:
            self.pipeline_paused.emit(novel_id)

        def _on_pipeline_complete(novel_id: int, **_: object) -> None:
            self.pipeline_complete.emit(novel_id)

        def _on_novel_added(novel_id: int, **_: object) -> None:
            self.novel_added.emit(novel_id)

        def _on_postprocess_started(novel_id: int, run_id: int = 0, **_: object) -> None:
            self.postprocess_started.emit(novel_id, run_id)

        def _on_postprocess_progress(novel_id: int, run_id: int = 0, stage: str = "", **_: object) -> None:
            self.postprocess_progress.emit(novel_id, run_id, stage)

        def _on_postprocess_issues_updated(
            novel_id: int,
            run_id: int = 0,
            open_count: int = 0,
            blocking_count: int = 0,
            **_: object,
        ) -> None:
            self.postprocess_issues_updated.emit(novel_id, run_id, open_count, blocking_count)

        def _on_postprocess_rerun_started(
            novel_id: int,
            run_id: int = 0,
            attempt_id: int = 0,
            **_: object,
        ) -> None:
            self.postprocess_rerun_started.emit(novel_id, run_id, attempt_id)

        def _on_postprocess_rerun_result(
            novel_id: int,
            run_id: int = 0,
            attempt_id: int = 0,
            status: str = "",
            **_: object,
        ) -> None:
            self.postprocess_rerun_result.emit(novel_id, run_id, attempt_id, status)

        def _on_postprocess_complete(
            novel_id: int,
            run_id: int = 0,
            ready_passed: bool = False,
            **_: object,
        ) -> None:
            self.postprocess_complete.emit(novel_id, run_id, ready_passed)

        def _on_postprocess_error(
            novel_id: int,
            run_id: int = 0,
            error: str = "",
            **_: object,
        ) -> None:
            self.postprocess_error.emit(novel_id, run_id, error)

        handlers: list[tuple[str, Callable[..., None]]] = [
            (CHAPTER_TRANSLATED, _on_chapter_translated),
            (EXTRACTION_PROGRESS, _on_extraction_progress),
            (EXTRACTION_STAGE1_PROGRESS, _on_extraction_stage1_progress),
            (EXTRACTION_STAGE2_PROGRESS, _on_extraction_stage2_progress),
            (SUMMARY_PROGRESS, _on_summary_progress),
            (ARC_SUMMARY_PROGRESS, _on_arc_summary_progress),
            (GLOSSARY_UPDATED, _on_glossary_updated),
            (PIPELINE_PROGRESS, _on_pipeline_progress),
            (PIPELINE_ERROR, _on_pipeline_error),
            (PIPELINE_PAUSED, _on_pipeline_paused),
            (PIPELINE_COMPLETE, _on_pipeline_complete),
            (NOVEL_ADDED, _on_novel_added),
            (POSTPROCESS_STARTED, _on_postprocess_started),
            (POSTPROCESS_PROGRESS, _on_postprocess_progress),
            (POSTPROCESS_ISSUES_UPDATED, _on_postprocess_issues_updated),
            (POSTPROCESS_RERUN_STARTED, _on_postprocess_rerun_started),
            (POSTPROCESS_RERUN_RESULT, _on_postprocess_rerun_result),
            (POSTPROCESS_COMPLETE, _on_postprocess_complete),
            (POSTPROCESS_ERROR, _on_postprocess_error),
        ]

        for event_name, handler in handlers:
            bus.on(event_name, handler)
            self._subscriptions.append((event_name, handler))

        logger.debug("AsyncBridge subscribed to %d bus events", len(self._subscriptions))

    def disconnect_bus(self) -> None:
        """Unregister event handlers from the singleton event bus."""
        for event_name, handler in self._subscriptions:
            bus.off(event_name, handler)
        self._subscriptions.clear()
