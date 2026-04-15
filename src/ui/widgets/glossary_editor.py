"""Glossary editor widget with filtering and CSV import/export."""

from __future__ import annotations

import asyncio
import csv
import logging
from collections import defaultdict

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)
from qasync import asyncSlot
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.config import get_config
from src.core.models import GlossaryCategory, Novel
from src.ui.bridge import AsyncBridge
from src.ui.models.glossary_model import GlossaryFilterProxyModel, GlossaryModel

logger = logging.getLogger(__name__)


class GlossaryEditorWidget(QWidget):
    """Glossary CRUD editor with filtering and conflict highlighting."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession], bridge: AsyncBridge, parent=None):
        super().__init__(parent)
        self._session_factory = session_factory
        self._bridge = bridge

        self.model = GlossaryModel(session_factory, bridge, self)
        self.proxy = GlossaryFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)

        main_layout = QVBoxLayout(self)

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Novel:"))
        self.novel_combo = QComboBox()
        self.novel_combo.currentIndexChanged.connect(self._on_novel_changed)
        filter_row.addWidget(self.novel_combo, stretch=2)

        filter_row.addWidget(QLabel("Filter:"))
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("source / target / context")
        self.search_edit.textChanged.connect(self.proxy.set_search_text)
        filter_row.addWidget(self.search_edit, stretch=3)

        filter_row.addWidget(QLabel("Category:"))
        self.category_combo = QComboBox()
        self.category_combo.addItem("All", "all")
        for category in GlossaryCategory:
            self.category_combo.addItem(category.value, category.value)
        self.category_combo.currentTextChanged.connect(self._on_category_changed)
        filter_row.addWidget(self.category_combo)

        filter_row.addWidget(QLabel("Tier:"))
        self.tier_combo = QComboBox()
        self.tier_combo.addItem("All", None)
        self.tier_combo.addItem("1", 1)
        self.tier_combo.addItem("2", 2)
        self.tier_combo.addItem("3", 3)
        self.tier_combo.currentIndexChanged.connect(self._on_tier_changed)
        filter_row.addWidget(self.tier_combo)

        self.locked_only_checkbox = QCheckBox("Locked only")
        self.locked_only_checkbox.toggled.connect(self.proxy.set_locked_only)
        filter_row.addWidget(self.locked_only_checkbox)

        main_layout.addLayout(filter_row)

        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSelectionBehavior(QTableView.SelectRows)
        self.table.setSelectionMode(QTableView.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSortingEnabled(False)
        main_layout.addWidget(self.table, stretch=1)

        button_row = QHBoxLayout()
        self.add_btn = QPushButton("Add")
        self.delete_btn = QPushButton("Delete")
        self.lock_btn = QPushButton("Lock")
        self.merge_btn = QPushButton("Merge")
        self.import_btn = QPushButton("Import CSV")
        self.export_btn = QPushButton("Export CSV")
        self.conflict_btn = QPushButton("Show Conflicts")

        self.add_btn.clicked.connect(self.add_entry)
        self.delete_btn.clicked.connect(self.delete_selected)
        self.lock_btn.clicked.connect(self.toggle_lock_selected)
        self.merge_btn.clicked.connect(self.merge_selected)
        self.import_btn.clicked.connect(self.import_csv)
        self.export_btn.clicked.connect(self.export_csv)
        self.conflict_btn.clicked.connect(self.show_conflicts)

        button_row.addWidget(self.add_btn)
        button_row.addWidget(self.delete_btn)
        button_row.addWidget(self.lock_btn)
        button_row.addWidget(self.merge_btn)
        button_row.addWidget(self.import_btn)
        button_row.addWidget(self.export_btn)
        button_row.addWidget(self.conflict_btn)
        button_row.addStretch(1)
        main_layout.addLayout(button_row)

        # --- Extract / Mature row ---
        extract_row = QHBoxLayout()
        extract_row.addWidget(QLabel("Chapters:"))
        self.extract_chapters_spin = QSpinBox()
        self.extract_chapters_spin.setRange(1, 999)
        self.extract_chapters_spin.setValue(5)
        self.extract_chapters_spin.setToolTip("Number of chapters to scan for glossary extraction")
        extract_row.addWidget(self.extract_chapters_spin)

        self.extract_btn = QPushButton("Extract Glossary")
        self.extract_btn.setToolTip("Run LLM-based glossary extraction on the first N chapters")
        self.extract_btn.clicked.connect(self.run_extract)
        extract_row.addWidget(self.extract_btn)

        self.mature_btn = QPushButton("Mature Glossary")
        self.mature_btn.setToolTip(
            "Merge duplicates, recompute confidence, and promote/demote tiers "
            "based on post-translation evidence"
        )
        self.mature_btn.clicked.connect(self.run_mature)
        extract_row.addWidget(self.mature_btn)
        extract_row.addStretch(1)
        main_layout.addLayout(extract_row)

        self.status_label = QLabel("Ready")
        main_layout.addWidget(self.status_label)

        bridge.novel_added.connect(self._on_novel_added)

        asyncio.create_task(self._initialize())

    async def _initialize(self) -> None:
        await self.refresh_novel_list()
        if self.novel_combo.count() > 0 and self.novel_combo.currentData() is not None:
            await self.model.refresh(int(self.novel_combo.currentData()))

    async def refresh_novel_list(self, select_novel_id: int | None = None) -> None:
        current = select_novel_id if select_novel_id is not None else self._current_novel_id()

        async with self._session_factory() as session:
            result = await session.execute(select(Novel.id, Novel.title).order_by(Novel.id))
            novels = result.all()

        self.novel_combo.blockSignals(True)
        self.novel_combo.clear()
        for novel_id, title in novels:
            self.novel_combo.addItem(f"[{novel_id}] {title}", novel_id)

        if current is not None:
            idx = self.novel_combo.findData(current)
            if idx >= 0:
                self.novel_combo.setCurrentIndex(idx)
            elif self.novel_combo.count() > 0:
                self.novel_combo.setCurrentIndex(0)
        elif self.novel_combo.count() > 0:
            self.novel_combo.setCurrentIndex(0)

        self.novel_combo.blockSignals(False)

    def _current_novel_id(self) -> int | None:
        value = self.novel_combo.currentData()
        return int(value) if value is not None else None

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
            await self.model.refresh(novel_id)

    def _selected_source_rows(self) -> list[int]:
        indexes = self.table.selectionModel().selectedRows()
        rows = {self.proxy.mapToSource(index).row() for index in indexes}
        return sorted(rows)

    def _selected_entry_ids(self) -> list[int]:
        ids: list[int] = []
        for row in self._selected_source_rows():
            entry_id = self.model.entry_id_at(row)
            if entry_id is not None:
                ids.append(entry_id)
        return ids

    def _on_novel_changed(self, *_args) -> None:
        novel_id = self._current_novel_id()
        if novel_id is None:
            return
        self.model.set_conflict_ids(set())
        asyncio.create_task(self.model.refresh(novel_id))

    def _on_novel_added(self, novel_id: int) -> None:
        asyncio.create_task(self.refresh_novel_list(select_novel_id=novel_id))

    def _on_category_changed(self, *_args) -> None:
        category = self.category_combo.currentData()
        self.proxy.set_category(str(category) if category is not None else "all")

    def _on_tier_changed(self, *_args) -> None:
        tier = self.tier_combo.currentData()
        self.proxy.set_tier(int(tier) if tier is not None else None)

    @asyncSlot()
    async def add_entry(self) -> None:
        novel_id = self._current_novel_id()
        if novel_id is None:
            return

        source, ok = QInputDialog.getText(self, "Add Glossary Entry", "Source term:")
        if not ok or not source.strip():
            return

        target, ok = QInputDialog.getText(self, "Add Glossary Entry", "Target term:")
        if not ok or not target.strip():
            return

        await self.model.add_entry(novel_id, source, target)
        self.status_label.setText("Added glossary entry")

    @asyncSlot()
    async def delete_selected(self) -> None:
        ids = self._selected_entry_ids()
        if not ids:
            return

        confirm = QMessageBox.question(
            self,
            "Delete Entries",
            f"Delete {len(ids)} selected entries?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return

        deleted = await self.model.delete_entries(ids)
        self.status_label.setText(f"Deleted {deleted} entries")

    @asyncSlot()
    async def toggle_lock_selected(self) -> None:
        rows = self._selected_source_rows()
        if not rows:
            return

        ids: list[int] = []
        states: list[bool] = []
        for row_index in rows:
            row = self.model.row_at(row_index)
            if row is None:
                continue
            ids.append(row.entry_id)
            states.append(row.locked)

        if not ids:
            return

        target_lock_state = not all(states)
        changed = await self.model.set_locked(ids, target_lock_state)
        self.status_label.setText(
            f"{'Locked' if target_lock_state else 'Unlocked'} {changed} entries"
        )

    @asyncSlot()
    async def merge_selected(self) -> None:
        ids = self._selected_entry_ids()
        if len(ids) < 2:
            self.status_label.setText("Select at least 2 entries to merge")
            return

        merged = await self.model.merge_entries(ids)
        self.status_label.setText(f"Merged {merged} duplicate entries")

    @staticmethod
    def _parse_bool(value) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        return str(value).strip().lower() in {"1", "true", "yes", "y", "locked"}

    @staticmethod
    def _parse_float(value, default: float = 1.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _parse_int(value, default: int = 2) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @asyncSlot()
    async def import_csv(self) -> None:
        novel_id = self._current_novel_id()
        if novel_id is None:
            return

        file_path, _ = QFileDialog.getOpenFileName(self, "Import Glossary CSV", "", "CSV Files (*.csv)")
        if not file_path:
            return

        try:
            with open(file_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
        except Exception as exc:
            QMessageBox.critical(self, "Import Failed", str(exc))
            return

        records: list[dict] = []
        for row in rows:
            source = (row.get("source_term") or row.get("source") or "").strip()
            target = (row.get("target_term") or row.get("target") or "").strip()
            category = (row.get("category") or "other").strip().lower()
            tier = self._parse_int(row.get("tier"), default=2)
            pinyin = (row.get("pinyin") or "").strip()
            context_note = (row.get("context_note") or row.get("context") or "").strip()
            locked = self._parse_bool(row.get("locked"))
            confidence = self._parse_float(row.get("confidence"), default=1.0)

            if not source or not target:
                continue

            records.append(
                {
                    "source_term": source,
                    "target_term": target,
                    "category": category,
                    "tier": tier,
                    "pinyin": pinyin,
                    "context_note": context_note,
                    "locked": locked,
                    "confidence": confidence,
                }
            )

            if "extraction_stage" in row:
                records[-1]["extraction_stage"] = (row.get("extraction_stage") or "").strip()
            if "extraction_provider" in row:
                records[-1]["extraction_provider"] = (row.get("extraction_provider") or "").strip()
            if "extraction_model" in row:
                records[-1]["extraction_model"] = (row.get("extraction_model") or "").strip()

        added, updated = await self.model.upsert_entries(novel_id, records)
        self.status_label.setText(f"Imported CSV: {added} added, {updated} updated")

    @asyncSlot()
    async def export_csv(self) -> None:
        novel_id = self._current_novel_id()
        if novel_id is None:
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Glossary CSV",
            f"novel-{novel_id}-glossary.csv",
            "CSV Files (*.csv)",
        )
        if not file_path:
            return

        fieldnames = [
            "source_term",
            "target_term",
            "category",
            "tier",
            "pinyin",
            "context_note",
            "locked",
            "confidence",
            "extraction_stage",
            "extraction_provider",
            "extraction_model",
        ]

        try:
            with open(file_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in self.model.rows():
                    writer.writerow(
                        {
                            "source_term": row.source_term,
                            "target_term": row.target_term,
                            "category": row.category.value,
                            "tier": row.tier,
                            "pinyin": row.pinyin,
                            "context_note": row.context_note,
                            "locked": row.locked,
                            "confidence": row.confidence,
                            "extraction_stage": row.extraction_stage,
                            "extraction_provider": row.extraction_provider,
                            "extraction_model": row.extraction_model,
                        }
                    )
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))
            return

        self.status_label.setText(f"Exported CSV to {file_path}")

    @asyncSlot()
    async def show_conflicts(self) -> None:
        rows = self.model.rows()
        by_source: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            by_source[row.source_term].add(row.target_term)

        conflict_sources = {source for source, targets in by_source.items() if len(targets) > 1}
        conflict_ids = {row.entry_id for row in rows if row.source_term in conflict_sources}
        self.model.set_conflict_ids(conflict_ids)

        if conflict_ids:
            self.status_label.setText(f"Highlighted {len(conflict_ids)} conflicting rows")
        else:
            self.status_label.setText("No conflicts found")

    @asyncSlot()
    async def run_extract(self) -> None:
        """Run LLM glossary extraction via TranslationPipeline."""
        novel_id = self._current_novel_id()
        if novel_id is None:
            return

        max_chapters = self.extract_chapters_spin.value()
        self.extract_btn.setEnabled(False)
        self.status_label.setText(f"Extracting glossary from {max_chapters} chapters...")

        try:
            from src.engine.pipeline import TranslationPipeline

            config = get_config()
            pipeline = TranslationPipeline(config, self._session_factory)
            terms = await pipeline.extract_glossary(novel_id, max_chapters=max_chapters)
            self.status_label.setText(f"Extraction complete: {len(terms)} terms found")
            await self.model.refresh(novel_id)
        except Exception as exc:
            logger.exception("Glossary extraction failed")
            self.status_label.setText(f"Extraction failed: {exc}")
        finally:
            self.extract_btn.setEnabled(True)

    @asyncSlot()
    async def run_mature(self) -> None:
        """Run glossary maturation: merge duplicates, recompute confidence, tier adjustments."""
        novel_id = self._current_novel_id()
        if novel_id is None:
            return

        confirm = QMessageBox.question(
            self,
            "Mature Glossary",
            "This will merge duplicates, recompute confidence scores, and "
            "promote/demote tiers based on post-translation evidence.\n\n"
            "Continue?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if confirm != QMessageBox.Yes:
            return

        self.mature_btn.setEnabled(False)
        self.status_label.setText("Maturing glossary...")

        try:
            from src.modules.postprocess.analyzer import (
                compute_mature_metrics_parallel,
                is_generic_lexical_auto_term,
                split_target_variants,
            )
            await self._do_mature(novel_id, compute_mature_metrics_parallel, is_generic_lexical_auto_term, split_target_variants)
        except ImportError:
            self.status_label.setText("Mature requires postprocess module")
        except Exception as exc:
            logger.exception("Glossary maturation failed")
            self.status_label.setText(f"Mature failed: {exc}")
        finally:
            self.mature_btn.setEnabled(True)

    async def _do_mature(self, novel_id: int, compute_metrics, is_generic, split_variants) -> None:
        """Core maturation logic aligned with postprocess analyzer contracts."""
        import math
        from collections import defaultdict

        from src.core.models import Chapter, ChapterStatus, GlossaryEntry

        min_chapters = 5
        min_match_ratio = 0.60

        async with self._session_factory() as session:
            result = await session.execute(
                select(GlossaryEntry)
                .where(GlossaryEntry.novel_id == novel_id)
                .order_by(GlossaryEntry.confidence.desc())
            )
            entries = list(result.scalars().all())
            if not entries:
                self.status_label.setText("No glossary entries to mature")
                return

            ch_result = await session.execute(
                select(Chapter.chapter_number, Chapter.raw_content, Chapter.translated_content)
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.status == ChapterStatus.TRANSLATED,
                    Chapter.raw_content != "",
                    Chapter.translated_content != "",
                )
                .order_by(Chapter.chapter_number.asc())
            )
            chapter_rows = [(row[0], row[1] or "", row[2] or "") for row in ch_result.all()]
            if not chapter_rows:
                self.status_label.setText("No translated chapters for maturation evidence")
                return

            by_source: dict[str, list[GlossaryEntry]] = defaultdict(list)
            for entry in entries:
                by_source[entry.source_term].append(entry)

            merged_count = 0
            deleted_ids: set[int] = set()
            for group in by_source.values():
                if len(group) < 2:
                    continue

                group.sort(key=lambda e: (bool(e.locked), float(e.confidence or 0.0)), reverse=True)
                keeper = group[0]
                keeper_aliases = list(keeper.aliases or [])
                for dup in group[1:]:
                    if dup.locked:
                        continue

                    if dup.target_term and dup.target_term != keeper.target_term and dup.target_term not in keeper_aliases:
                        keeper_aliases.append(dup.target_term)

                    for alias in list(dup.aliases or []):
                        if isinstance(alias, str) and alias and alias not in keeper_aliases:
                            keeper_aliases.append(alias)

                    deleted_ids.add(dup.id)
                    await session.delete(dup)
                    merged_count += 1

                keeper.aliases = keeper_aliases

            await session.flush()

            active_entries = [entry for entry in entries if entry.id not in deleted_ids]
            if not active_entries:
                await session.commit()
                self.status_label.setText(f"Mature complete: {merged_count} merged, 0 promoted, 0 demoted")
                return

            analysis_rows = [
                (raw_text, translated_text, translated_text.lower())
                for _, raw_text, translated_text in chapter_rows
            ]

            payload_by_id: dict[int, dict] = {}
            entry_payloads: list[dict] = []
            for entry in active_entries:
                category_value = entry.category.value if hasattr(entry.category, "value") else str(entry.category)
                payload = {
                    "id": entry.id,
                    "source_term": entry.source_term or "",
                    "target_variants": split_variants(entry.target_term, entry.aliases),
                    "category": category_value,
                    "auto_extracted": bool(entry.auto_extracted),
                }
                payload_by_id[entry.id] = payload
                entry_payloads.append(payload)

            metrics_by_entry = compute_metrics(
                chapter_rows=analysis_rows,
                entry_payloads=entry_payloads,
            )

            for entry in active_entries:
                metrics_by_entry.setdefault(
                    entry.id,
                    {
                        "id": entry.id,
                        "source_chapters": 0,
                        "source_occurrences": 0,
                        "target_chapters": 0,
                        "target_occurrences": 0,
                    },
                )

            max_source_chapters = max(
                (row["source_chapters"] for row in metrics_by_entry.values()),
                default=1,
            )
            max_source_chapters = max(1, max_source_chapters)

            promoted = 0
            demoted = 0
            confidence_updated = 0

            for entry in active_entries:
                metrics = metrics_by_entry.get(entry.id, {})
                source_chapters = int(metrics.get("source_chapters", 0))
                source_occurrences = int(metrics.get("source_occurrences", 0))
                target_chapters = int(metrics.get("target_chapters", 0))
                target_occurrences = int(metrics.get("target_occurrences", 0))

                chapter_match_ratio = target_chapters / source_chapters if source_chapters > 0 else 0.0
                occurrence_match_ratio = (
                    min(1.0, target_occurrences / source_occurrences)
                    if source_occurrences > 0
                    else 0.0
                )

                freq_score = math.log1p(source_chapters) / math.log1p(max_source_chapters)
                adherence_score = (chapter_match_ratio * 0.65) + (occurrence_match_ratio * 0.35)
                computed_confidence = round(
                    max(0.05, min(0.99, 0.15 + (0.35 * freq_score) + (0.50 * adherence_score))),
                    3,
                )

                prev_confidence = float(entry.confidence or 0.0)
                if entry.locked:
                    computed_confidence = max(prev_confidence, computed_confidence)
                if abs(prev_confidence - computed_confidence) >= 0.02:
                    confidence_updated += 1
                entry.confidence = computed_confidence

                if entry.locked:
                    continue

                payload = payload_by_id.get(entry.id, {})
                generic_lexical_noise = is_generic(
                    source_term=entry.source_term or "",
                    category=payload.get("category", "other"),
                    auto_extracted=bool(payload.get("auto_extracted", False)),
                    source_chapters=source_chapters,
                    min_chapters=min_chapters,
                    target_variants=payload.get("target_variants", []),
                )

                desired_tier = entry.tier
                if entry.auto_extracted:
                    if source_chapters >= min_chapters and chapter_match_ratio >= min_match_ratio:
                        desired_tier = 1
                    elif source_chapters <= 1 and chapter_match_ratio < 0.50:
                        desired_tier = 3
                    else:
                        desired_tier = 2

                    if generic_lexical_noise:
                        desired_tier = 3

                if desired_tier != entry.tier:
                    if desired_tier < entry.tier:
                        promoted += 1
                    else:
                        demoted += 1
                    entry.tier = desired_tier

            await session.commit()

        self.status_label.setText(
            "Mature complete: "
            f"{merged_count} merged, {promoted} promoted, {demoted} demoted, "
            f"{confidence_updated} confidence updates"
        )
        await self.model.refresh(novel_id)
