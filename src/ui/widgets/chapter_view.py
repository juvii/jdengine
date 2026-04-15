"""Side-by-side chapter reader/editor."""

from __future__ import annotations

import asyncio
import logging
from datetime import timezone

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QTextCharFormat
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from qasync import asyncSlot
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.events import CHAPTER_TRANSLATED, bus
from src.core.models import Chapter, ChapterStatus, GlossaryCategory, GlossaryEntry, Novel, TranslationHistory
from src.ui.bridge import AsyncBridge
from src.ui.dialogs.history_dialog import HistoryDialog
from src.ui.widgets.base import CollapsibleSection

logger = logging.getLogger(__name__)


class ChapterViewWidget(QWidget):
    """Source/translation reader with inline edit support."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession], bridge: AsyncBridge, parent=None):
        super().__init__(parent)
        self._session_factory = session_factory
        self._bridge = bridge

        self._current_novel_id: int | None = None
        self._current_chapter_id: int | None = None
        self._current_chapter_number: int | None = None
        self._pending_focus_chapter: int | None = None
        self._source_terms: list[str] = []
        self._target_terms: list[str] = []
        self._glossary_by_category: dict[str, list[tuple[str, str, str]]] = {}
        self._sync_guard = False

        main_layout = QVBoxLayout(self)

        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("Novel:"))
        self.novel_combo = QComboBox()
        self.novel_combo.currentIndexChanged.connect(self._on_novel_changed)
        top_row.addWidget(self.novel_combo, stretch=2)

        top_row.addWidget(QLabel("Chapter:"))
        self.prev_btn = QPushButton("\u25c0")
        self.next_btn = QPushButton("\u25b6")
        self.chapter_spin = QSpinBox()
        self.chapter_spin.setMinimum(0)
        self.chapter_spin.setMaximum(0)
        self.chapter_spin.valueChanged.connect(self._on_chapter_changed)

        self.prev_btn.clicked.connect(self._go_prev)
        self.next_btn.clicked.connect(self._go_next)

        top_row.addWidget(self.prev_btn)
        top_row.addWidget(self.chapter_spin)
        top_row.addWidget(self.next_btn)
        top_row.addStretch(1)
        main_layout.addLayout(top_row)

        title_row = QHBoxLayout()
        title_row.addWidget(QLabel("Original Title:"))
        self.title_original_edit = QLineEdit()
        self.title_original_edit.setReadOnly(True)
        title_row.addWidget(self.title_original_edit, stretch=2)

        title_row.addWidget(QLabel("Translated Title:"))
        self.title_translated_edit = QLineEdit()
        title_row.addWidget(self.title_translated_edit, stretch=2)
        main_layout.addLayout(title_row)

        # --- Collapsible metrics panel ---
        self._metrics_section = CollapsibleSection("Chapter Metrics", expanded=False, parent=self)
        metrics_layout = self._metrics_section.content_layout
        metrics_row1 = QHBoxLayout()
        self._metric_status = QLabel("Status: \u2014")
        self._metric_tokens = QLabel("Tokens: \u2014")
        self._metric_cost = QLabel("Cost: \u2014")
        self._metric_duration = QLabel("Duration: \u2014")
        metrics_row1.addWidget(self._metric_status)
        metrics_row1.addWidget(self._metric_tokens)
        metrics_row1.addWidget(self._metric_cost)
        metrics_row1.addWidget(self._metric_duration)
        metrics_row1.addStretch(1)
        metrics_layout.addLayout(metrics_row1)

        metrics_row2 = QHBoxLayout()
        self._metric_cache = QLabel("Cache: \u2014")
        self._metric_model = QLabel("Model: \u2014")
        self._metric_timestamp = QLabel("Updated: \u2014")
        metrics_row2.addWidget(self._metric_cache)
        metrics_row2.addWidget(self._metric_model)
        metrics_row2.addWidget(self._metric_timestamp)
        metrics_row2.addStretch(1)
        metrics_layout.addLayout(metrics_row2)

        metrics_row3 = QHBoxLayout()
        self._metric_glossary_scan = QLabel("Glossary Scan: \u2014")
        self._metric_extraction_error = QLabel("Extraction Error: \u2014")
        self._metric_extraction_error.setObjectName("secondary")
        self._metric_extraction_error.setWordWrap(True)
        metrics_row3.addWidget(self._metric_glossary_scan)
        metrics_row3.addWidget(self._metric_extraction_error, stretch=1)
        metrics_layout.addLayout(metrics_row3)
        main_layout.addWidget(self._metrics_section)

        # --- Collapsible summary panel ---
        self._summary_section = CollapsibleSection("Summary", expanded=True, parent=self)
        self._summary_label = QLabel("No summary available")
        self._summary_label.setWordWrap(True)
        self._summary_section.content_layout.addWidget(self._summary_label)
        main_layout.addWidget(self._summary_section)

        splitter = QSplitter(Qt.Horizontal)
        self.source_edit = QTextEdit()
        self.source_edit.setReadOnly(True)
        self.source_edit.setPlaceholderText("Source chapter text")

        self.translation_edit = QTextEdit()
        self.translation_edit.setPlaceholderText("Translated chapter text")

        splitter.addWidget(self.source_edit)
        splitter.addWidget(self.translation_edit)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        main_layout.addWidget(splitter, stretch=1)

        bottom_row = QHBoxLayout()
        self.save_btn = QPushButton("Save Edits")
        self.save_btn.clicked.connect(self.save_edits)
        self.history_btn = QPushButton("History")
        self.history_btn.clicked.connect(self._open_history)
        self.retranslate_btn = QPushButton("Re-translate")
        self.retranslate_btn.setToolTip("Reset chapter to SCRAPED and queue for re-translation")
        self.retranslate_btn.clicked.connect(self._retranslate_chapter)
        self.edit_source_checkbox = QCheckBox("Edit Source")
        self.edit_source_checkbox.toggled.connect(self._on_edit_source_toggled)
        self.status_label = QLabel("Ready")
        bottom_row.addWidget(self.edit_source_checkbox)
        bottom_row.addWidget(self.save_btn)
        bottom_row.addWidget(self.history_btn)
        bottom_row.addWidget(self.retranslate_btn)
        bottom_row.addWidget(self.status_label, stretch=1)
        main_layout.addLayout(bottom_row)

        self.source_edit.verticalScrollBar().valueChanged.connect(self._sync_source_scroll)
        self.translation_edit.verticalScrollBar().valueChanged.connect(self._sync_translation_scroll)

        bridge.chapter_translated.connect(self._on_chapter_translated)
        bridge.glossary_updated.connect(self._on_glossary_updated)
        bridge.novel_added.connect(self._on_novel_added)

        asyncio.create_task(self._initialize())

    async def _initialize(self) -> None:
        await self.refresh_novel_list()
        novel_id = self._current_novel_id
        if novel_id is not None:
            await self._load_novel_context(novel_id)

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

    def focus_chapter(self, chapter_number: int) -> None:
        """Focus a specific chapter number in the current novel view."""
        if chapter_number <= 0:
            return
        minimum = self.chapter_spin.minimum()
        maximum = self.chapter_spin.maximum()
        if minimum <= chapter_number <= maximum:
            self.chapter_spin.setValue(chapter_number)
        else:
            self._pending_focus_chapter = chapter_number

    async def _set_novel_after_refresh(self, novel_id: int) -> None:
        await self.refresh_novel_list(select_novel_id=novel_id)
        idx = self.novel_combo.findData(novel_id)
        if idx >= 0:
            self.novel_combo.setCurrentIndex(idx)
            await self._load_novel_context(novel_id)

    def _on_novel_added(self, novel_id: int) -> None:
        asyncio.create_task(self.refresh_novel_list(select_novel_id=novel_id))

    def _on_novel_changed(self, *_args) -> None:
        value = self.novel_combo.currentData()
        if value is None:
            return
        novel_id = int(value)
        self._current_novel_id = novel_id
        asyncio.create_task(self._load_novel_context(novel_id))

    async def _load_novel_context(self, novel_id: int) -> None:
        await self._load_glossary_terms(novel_id)

        async with self._session_factory() as session:
            bounds = await session.execute(
                select(func.min(Chapter.chapter_number), func.max(Chapter.chapter_number))
                .where(Chapter.novel_id == novel_id)
            )
            min_num, max_num = bounds.one()

        if min_num is None or max_num is None:
            self.chapter_spin.blockSignals(True)
            self.chapter_spin.setRange(0, 0)
            self.chapter_spin.setValue(0)
            self.chapter_spin.blockSignals(False)
            self._current_chapter_id = None
            self._current_chapter_number = None
            self.title_original_edit.clear()
            self.title_translated_edit.clear()
            self.source_edit.clear()
            self.translation_edit.clear()
            self._reset_chapter_panels()
            return

        self.chapter_spin.blockSignals(True)
        self.chapter_spin.setRange(int(min_num), int(max_num))
        target = self.chapter_spin.value()
        if self._pending_focus_chapter is not None:
            target = self._pending_focus_chapter
            self._pending_focus_chapter = None
        if target < min_num or target > max_num:
            target = int(min_num)
        self.chapter_spin.setValue(target)
        self.chapter_spin.blockSignals(False)

        await self._load_chapter(novel_id, int(target))

    def _go_prev(self) -> None:
        value = self.chapter_spin.value()
        if value > self.chapter_spin.minimum():
            self.chapter_spin.setValue(value - 1)

    def _go_next(self) -> None:
        value = self.chapter_spin.value()
        if value < self.chapter_spin.maximum():
            self.chapter_spin.setValue(value + 1)

    def _on_chapter_changed(self, value: int) -> None:
        if self._current_novel_id is None or value <= 0:
            return
        asyncio.create_task(self._load_chapter(self._current_novel_id, value))

    def _reset_chapter_panels(self) -> None:
        self._metric_status.setText("Status: \u2014")
        self._metric_tokens.setText("Tokens: \u2014")
        self._metric_cost.setText("Cost: \u2014")
        self._metric_duration.setText("Duration: \u2014")
        self._metric_cache.setText("Cache: \u2014")
        self._metric_model.setText("Model: \u2014")
        self._metric_timestamp.setText("Updated: \u2014")
        self._metric_glossary_scan.setText("Glossary Scan: \u2014")
        self._metric_extraction_error.setText("Extraction Error: \u2014")
        self._metric_extraction_error.setToolTip("")
        self._summary_label.setText("No summary available")

    async def _load_chapter(self, novel_id: int, chapter_number: int) -> None:
        async with self._session_factory() as session:
            result = await session.execute(
                select(Chapter)
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.chapter_number == chapter_number,
                )
                .limit(1)
            )
            chapter = result.scalar_one_or_none()

        if not chapter:
            self._current_chapter_id = None
            self._current_chapter_number = None
            self.title_original_edit.clear()
            self.title_translated_edit.clear()
            self.source_edit.clear()
            self.translation_edit.clear()
            self._reset_chapter_panels()
            self.status_label.setText(f"Chapter {chapter_number} not found")
            return

        self._current_chapter_id = chapter.id
        self._current_chapter_number = chapter.chapter_number
        self.title_original_edit.setText(chapter.title_original or "")
        self.title_translated_edit.setText(chapter.title_translated or "")
        self.source_edit.setPlainText(chapter.raw_content or "")
        self.translation_edit.setPlainText(chapter.translated_content or "")
        self.status_label.setText(f"Loaded chapter {chapter.chapter_number}")

        # Update metrics panel
        self._metric_status.setText(f"Status: {chapter.status.value}")
        src_tok = chapter.token_count_source or 0
        tgt_tok = chapter.token_count_target or 0
        self._metric_tokens.setText(f"Tokens: {src_tok:,} in / {tgt_tok:,} out")
        cost = chapter.translation_cost_usd or 0.0
        self._metric_cost.setText(f"Cost: ${cost:.4f}")
        dur_ms = chapter.translation_duration_ms or 0
        if dur_ms > 0:
            self._metric_duration.setText(f"Duration: {dur_ms / 1000:.1f}s")
        else:
            self._metric_duration.setText("Duration: \u2014")
        hit = chapter.cache_hit_tokens or 0
        miss = chapter.cache_miss_tokens or 0
        total_cache = hit + miss
        rate = f"{hit / total_cache * 100:.0f}%" if total_cache > 0 else "\u2014"
        self._metric_cache.setText(f"Cache: {rate} ({hit:,} hit)")
        model_label = chapter.translation_model or "\u2014"
        self._metric_model.setText(f"Model: {model_label}")
        ts = chapter.updated_at if hasattr(chapter, "updated_at") else None
        if ts:
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            self._metric_timestamp.setText(f"Updated: {ts.strftime('%Y-%m-%d %H:%M')}")
        else:
            self._metric_timestamp.setText("Updated: \u2014")

        extraction_error = (chapter.extraction_error or "").strip()
        if extraction_error:
            self._metric_glossary_scan.setText("Glossary Scan: failed")
            first_line = extraction_error.splitlines()[0]
            if len(first_line) > 120:
                first_line = f"{first_line[:119].rstrip()}…"
            self._metric_extraction_error.setText(f"Extraction Error: {first_line}")
            self._metric_extraction_error.setToolTip(extraction_error)
        elif chapter.glossary_extracted:
            self._metric_glossary_scan.setText("Glossary Scan: done")
            self._metric_extraction_error.setText("Extraction Error: \u2014")
            self._metric_extraction_error.setToolTip("")
        else:
            self._metric_glossary_scan.setText("Glossary Scan: pending")
            self._metric_extraction_error.setText("Extraction Error: \u2014")
            self._metric_extraction_error.setToolTip("")

        # Update summary panel
        summary = (chapter.summary or "").strip()
        self._summary_label.setText(summary if summary else "No summary available")

        self._apply_glossary_highlighting()

    # Category → (source highlight color, target highlight color)
    _CATEGORY_COLORS: dict[str, tuple[str, str]] = {
        GlossaryCategory.CHARACTER.value: ("#fff2a8", "#d8f5c0"),
        GlossaryCategory.PLACE.value: ("#b4d8f5", "#b4d8f5"),
        GlossaryCategory.TECHNIQUE.value: ("#f5c0d8", "#f5c0d8"),
        GlossaryCategory.RANK.value: ("#d8c0f5", "#d8c0f5"),
        GlossaryCategory.ARTIFACT.value: ("#f5e0b4", "#f5e0b4"),
        GlossaryCategory.FACTION.value: ("#c0f5e0", "#c0f5e0"),
        GlossaryCategory.CULTIVATION.value: ("#f5d8b4", "#f5d8b4"),
        GlossaryCategory.OTHER.value: ("#e0e0e0", "#e0e0e0"),
    }
    _DEFAULT_COLORS = ("#fff2a8", "#d8f5c0")

    async def _load_glossary_terms(self, novel_id: int) -> None:
        async with self._session_factory() as session:
            result = await session.execute(
                select(
                    GlossaryEntry.source_term,
                    GlossaryEntry.target_term,
                    GlossaryEntry.category,
                    GlossaryEntry.context_note,
                )
                .where(GlossaryEntry.novel_id == novel_id)
            )
            rows = result.all()

        self._source_terms = [source for source, _, _, _ in rows if source]
        self._target_terms = [target for _, target, _, _ in rows if target]
        # Group by category for per-category highlighting
        by_cat: dict[str, list[tuple[str, str, str]]] = {}
        for source, target, category, context_note in rows:
            cat = category.value if hasattr(category, "value") else str(category)
            by_cat.setdefault(cat, []).append((source or "", target or "", context_note or ""))
        self._glossary_by_category = by_cat

    def _build_highlights_with_tooltip(
        self,
        editor: QTextEdit,
        terms: list[tuple[str, str]],  # (term, tooltip)
        bg_color: str,
    ) -> list:
        selections: list[QTextEdit.ExtraSelection] = []
        if not terms:
            return selections

        doc = editor.document()
        seen: set[str] = set()
        # De-duplicate, longest first
        unique: list[tuple[str, str]] = []
        for term, tooltip in terms:
            t = term.strip()
            if t and t not in seen:
                seen.add(t)
                unique.append((t, tooltip))
        unique.sort(key=lambda x: len(x[0]), reverse=True)

        for term, tooltip in unique:
            fmt = QTextCharFormat()
            fmt.setBackground(QColor(bg_color))
            if tooltip:
                fmt.setToolTip(tooltip)
            cursor = doc.find(term)
            while not cursor.isNull():
                selection = QTextEdit.ExtraSelection()
                selection.cursor = cursor
                selection.format = fmt
                selections.append(selection)
                cursor = doc.find(term, cursor.selectionEnd())

        return selections

    def _apply_glossary_highlighting(self) -> None:
        source_sels: list = []
        target_sels: list = []

        for cat, entries in self._glossary_by_category.items():
            src_color, tgt_color = self._CATEGORY_COLORS.get(cat, self._DEFAULT_COLORS)
            source_terms = [(s, f"{t} ({cat})\n{ctx}" if ctx else f"{t} ({cat})") for s, t, ctx in entries if s]
            target_terms = [(t, f"{s} ({cat})\n{ctx}" if ctx else f"{s} ({cat})") for s, t, ctx in entries if t]
            source_sels.extend(self._build_highlights_with_tooltip(self.source_edit, source_terms, src_color))
            target_sels.extend(self._build_highlights_with_tooltip(self.translation_edit, target_terms, tgt_color))

        self.source_edit.setExtraSelections(source_sels)
        self.translation_edit.setExtraSelections(target_sels)

    def _sync_source_scroll(self, value: int) -> None:
        if self._sync_guard:
            return
        self._sync_scroll(self.source_edit, self.translation_edit, value)

    def _sync_translation_scroll(self, value: int) -> None:
        if self._sync_guard:
            return
        self._sync_scroll(self.translation_edit, self.source_edit, value)

    def _sync_scroll(self, source_edit: QTextEdit, target_edit: QTextEdit, source_value: int) -> None:
        source_bar = source_edit.verticalScrollBar()
        target_bar = target_edit.verticalScrollBar()

        source_max = max(source_bar.maximum(), 1)
        target_max = target_bar.maximum()
        ratio = source_value / source_max
        mapped = int(round(ratio * target_max))

        self._sync_guard = True
        target_bar.setValue(mapped)
        self._sync_guard = False

    def _on_chapter_translated(self, novel_id: int, chapter_num: int, _summary: str) -> None:
        if self._current_novel_id != novel_id:
            return
        if self._current_chapter_number == chapter_num:
            asyncio.create_task(self._load_chapter(novel_id, chapter_num))

    def _on_glossary_updated(self, novel_id: int, _term_count: int) -> None:
        if self._current_novel_id != novel_id:
            return
        asyncio.create_task(self._reload_glossary_for_current_novel())

    def _open_history(self) -> None:
        """Open translation history dialog for the current chapter."""
        if self._current_chapter_id is None or self._current_chapter_number is None:
            return
        dialog = HistoryDialog(
            self._session_factory,
            self._current_chapter_id,
            self._current_chapter_number,
            parent=self,
        )
        dialog.restored.connect(self._on_history_restored)
        asyncio.create_task(self._show_history_dialog(dialog))

    async def _show_history_dialog(self, dialog: HistoryDialog) -> None:
        await dialog.load()
        dialog.show()

    def _on_history_restored(self, chapter_id: int) -> None:
        """Reload the chapter after a history restore."""
        if self._current_chapter_id == chapter_id and self._current_novel_id is not None:
            asyncio.create_task(
                self._load_chapter(self._current_novel_id, self._current_chapter_number)
            )

    def _retranslate_chapter(self) -> None:
        """Reset chapter to SCRAPED and trigger single-chapter translation."""
        if self._current_chapter_id is None or self._current_novel_id is None:
            return
        asyncio.create_task(self._do_retranslate())

    async def _do_retranslate(self) -> None:
        chapter_id = self._current_chapter_id
        novel_id = self._current_novel_id
        if chapter_id is None or novel_id is None:
            return

        async with self._session_factory() as session:
            chapter = await session.get(Chapter, chapter_id)
            if not chapter:
                self.status_label.setText("Chapter not found")
                return

            # Save current translation as history before resetting
            if chapter.translated_content:
                max_ver = await session.execute(
                    select(func.max(TranslationHistory.version))
                    .where(TranslationHistory.chapter_id == chapter_id)
                )
                next_version = (max_ver.scalar() or 0) + 1
                history = TranslationHistory(
                    chapter_id=chapter_id,
                    version=next_version,
                    translated_content=chapter.translated_content,
                    summary=chapter.summary or "",
                    translator_model=chapter.translation_model or "",
                    tokens_input=chapter.token_count_source,
                    tokens_output=chapter.token_count_target,
                )
                session.add(history)

            chapter.status = ChapterStatus.SCRAPED
            chapter.translated_content = ""
            chapter.summary = ""
            await session.commit()
            ch_num = chapter.chapter_number

        self.status_label.setText(f"Chapter {ch_num} reset to SCRAPED — start translation to re-translate")
        await self._load_chapter(novel_id, ch_num)

    def _on_edit_source_toggled(self, checked: bool) -> None:
        self.source_edit.setReadOnly(not checked)
        self.title_original_edit.setReadOnly(not checked)

    async def _reload_glossary_for_current_novel(self) -> None:
        if self._current_novel_id is None:
            return
        await self._load_glossary_terms(self._current_novel_id)
        self._apply_glossary_highlighting()

    @asyncSlot()
    async def save_edits(self) -> None:
        chapter_id = self._current_chapter_id
        if chapter_id is None:
            return

        new_title_original = self.title_original_edit.text()
        new_title_translated = self.title_translated_edit.text()
        new_source = self.source_edit.toPlainText()
        new_translation = self.translation_edit.toPlainText()

        async with self._session_factory() as session:
            chapter = await session.get(Chapter, chapter_id)
            if not chapter:
                self.status_label.setText("Chapter no longer exists")
                return

            title_original_changed = (chapter.title_original or "") != new_title_original
            title_translated_changed = (chapter.title_translated or "") != new_title_translated
            source_changed = (chapter.raw_content or "") != new_source
            translation_changed = (chapter.translated_content or "") != new_translation

            if not title_original_changed and not title_translated_changed and not source_changed and not translation_changed:
                self.status_label.setText("No changes to save")
                return

            if translation_changed:
                max_version_result = await session.execute(
                    select(func.max(TranslationHistory.version)).where(TranslationHistory.chapter_id == chapter.id)
                )
                next_version = (max_version_result.scalar() or 0) + 1

                history = TranslationHistory(
                    chapter_id=chapter.id,
                    version=next_version,
                    translated_content=chapter.translated_content or "",
                    summary=chapter.summary or "",
                    translator_model=chapter.translation_model or "",
                    tokens_input=chapter.token_count_source,
                    tokens_output=chapter.token_count_target,
                )
                session.add(history)

                chapter.translated_content = new_translation
                if chapter.status in {ChapterStatus.PENDING, ChapterStatus.SCRAPED, ChapterStatus.TRANSLATING}:
                    chapter.status = ChapterStatus.TRANSLATED

            if source_changed:
                chapter.raw_content = new_source
            if title_original_changed:
                chapter.title_original = new_title_original
            if title_translated_changed:
                chapter.title_translated = new_title_translated

            await session.commit()

            if translation_changed:
                await bus.emit(
                    CHAPTER_TRANSLATED,
                    novel_id=chapter.novel_id,
                    chapter_num=chapter.chapter_number,
                    summary=chapter.summary or "",
                )

        changed_parts: list[str] = []
        if title_original_changed or title_translated_changed:
            changed_parts.append("title")
        if source_changed:
            changed_parts.append("source")
        if translation_changed:
            changed_parts.append("translation")

        if changed_parts:
            parts = " + ".join(changed_parts)
            self.status_label.setText(f"Saved {parts} for chapter {self._current_chapter_number}")
        else:
            self.status_label.setText(f"Saved chapter {self._current_chapter_number}")
