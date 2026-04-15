"""Editable glossary table model and filter proxy."""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from dataclasses import dataclass

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSortFilterProxyModel, Qt
from PySide6.QtGui import QColor
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import GlossaryCategory, GlossaryEntry
from src.ui.bridge import AsyncBridge

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class GlossaryRow:
    entry_id: int
    source_term: str
    target_term: str
    category: GlossaryCategory
    tier: int
    pinyin: str
    context_note: str
    locked: bool
    confidence: float
    extraction_stage: str
    extraction_provider: str
    extraction_model: str


class GlossaryModel(QAbstractTableModel):
    """Editable glossary model backed by database rows."""

    HEADERS = [
        "Source",
        "Target",
        "Category",
        "Tier",
        "Pinyin",
        "Context",
        "Locked",
        "Confidence",
        "AI",
    ]

    COL_SOURCE = 0
    COL_TARGET = 1
    COL_CATEGORY = 2
    COL_TIER = 3
    COL_PINYIN = 4
    COL_CONTEXT = 5
    COL_LOCKED = 6
    COL_CONFIDENCE = 7
    COL_AI = 8

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        bridge: AsyncBridge,
        parent=None,
    ):
        super().__init__(parent)
        self._session_factory = session_factory
        self._rows: list[GlossaryRow] = []
        self._novel_id: int | None = None
        self._conflict_ids: set[int] = set()

        bridge.glossary_updated.connect(self._on_glossary_updated)

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        if parent.isValid():
            return 0
        return len(self._rows)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        if parent.isValid():
            return 0
        return len(self.HEADERS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole):  # noqa: N802
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal and 0 <= section < len(self.HEADERS):
            return self.HEADERS[section]
        return None

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):  # noqa: N802
        if not index.isValid() or not (0 <= index.row() < len(self._rows)):
            return None

        row = self._rows[index.row()]
        col = index.column()

        if role in {Qt.DisplayRole, Qt.EditRole}:
            if col == self.COL_SOURCE:
                return row.source_term
            if col == self.COL_TARGET:
                return row.target_term
            if col == self.COL_CATEGORY:
                return row.category.value
            if col == self.COL_TIER:
                return row.tier
            if col == self.COL_PINYIN:
                return row.pinyin
            if col == self.COL_CONTEXT:
                return row.context_note
            if col == self.COL_LOCKED:
                return row.locked
            if col == self.COL_CONFIDENCE:
                return f"{row.confidence:.2f}" if role == Qt.DisplayRole else row.confidence
            if col == self.COL_AI:
                bits = [bit for bit in [row.extraction_stage, row.extraction_provider, row.extraction_model] if bit]
                return "/".join(bits)

        if role == Qt.CheckStateRole and col == self.COL_LOCKED:
            return Qt.Checked if row.locked else Qt.Unchecked

        if role == Qt.TextAlignmentRole and col in {self.COL_TIER, self.COL_CONFIDENCE}:
            return int(Qt.AlignRight | Qt.AlignVCenter)

        if role == Qt.BackgroundRole and row.entry_id in self._conflict_ids:
            return QColor("#ffd6d6")

        return None

    def flags(self, index: QModelIndex) -> Qt.ItemFlags:  # noqa: N802
        if not index.isValid():
            return Qt.NoItemFlags

        flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled
        col = index.column()

        if col in {self.COL_TARGET, self.COL_CATEGORY, self.COL_TIER, self.COL_CONTEXT}:
            flags |= Qt.ItemIsEditable
        elif col == self.COL_LOCKED:
            flags |= Qt.ItemIsEditable | Qt.ItemIsUserCheckable

        return flags

    def setData(self, index: QModelIndex, value, role: int = Qt.EditRole) -> bool:  # noqa: N802
        if not index.isValid() or not (0 <= index.row() < len(self._rows)):
            return False

        row = self._rows[index.row()]
        col = index.column()

        field_name: str | None = None
        parsed_value = None

        try:
            if col == self.COL_TARGET and role == Qt.EditRole:
                field_name = "target_term"
                parsed_value = str(value).strip()
                row.target_term = parsed_value

            elif col == self.COL_CATEGORY and role == Qt.EditRole:
                field_name = "category"
                parsed_value = GlossaryCategory(str(value).strip().lower())
                row.category = parsed_value

            elif col == self.COL_TIER and role == Qt.EditRole:
                field_name = "tier"
                parsed_value = int(value)
                if parsed_value < 1 or parsed_value > 3:
                    raise ValueError("Tier must be 1, 2, or 3")
                row.tier = parsed_value

            elif col == self.COL_CONTEXT and role == Qt.EditRole:
                field_name = "context_note"
                parsed_value = str(value)
                row.context_note = parsed_value

            elif col == self.COL_LOCKED and role in {Qt.EditRole, Qt.CheckStateRole}:
                field_name = "locked"
                if role == Qt.CheckStateRole:
                    parsed_value = value == Qt.Checked
                else:
                    parsed_value = bool(value)
                row.locked = parsed_value

            else:
                return False

        except Exception:
            logger.exception("Invalid glossary edit for row=%s col=%s value=%r", index.row(), col, value)
            return False

        self.dataChanged.emit(index, index)
        asyncio.create_task(self._persist_update(row.entry_id, field_name, parsed_value))
        return True

    def rows(self) -> list[GlossaryRow]:
        return list(self._rows)

    def row_at(self, row: int) -> GlossaryRow | None:
        if 0 <= row < len(self._rows):
            return self._rows[row]
        return None

    def entry_id_at(self, row: int) -> int | None:
        row_obj = self.row_at(row)
        return row_obj.entry_id if row_obj else None

    def set_conflict_ids(self, entry_ids: set[int]) -> None:
        self._conflict_ids = set(entry_ids)
        if not self._rows:
            return
        top_left = self.index(0, 0)
        bottom_right = self.index(len(self._rows) - 1, len(self.HEADERS) - 1)
        self.dataChanged.emit(top_left, bottom_right, [Qt.BackgroundRole])

    def _on_glossary_updated(self, novel_id: int, _term_count: int) -> None:
        if self._novel_id is not None and novel_id == self._novel_id:
            asyncio.create_task(self.refresh(novel_id))

    async def _persist_update(self, entry_id: int, field_name: str, parsed_value) -> None:
        try:
            async with self._session_factory() as session:
                entry = await session.get(GlossaryEntry, entry_id)
                if not entry:
                    return
                setattr(entry, field_name, parsed_value)
                await session.commit()
        except Exception:
            logger.exception("Failed to persist glossary update entry=%s field=%s", entry_id, field_name)
            if self._novel_id is not None:
                await self.refresh(self._novel_id)

    async def refresh(self, novel_id: int | None = None) -> None:
        if novel_id is not None:
            self._novel_id = novel_id

        if self._novel_id is None:
            self.beginResetModel()
            self._rows = []
            self._conflict_ids.clear()
            self.endResetModel()
            return

        stmt = (
            select(GlossaryEntry)
            .where(GlossaryEntry.novel_id == self._novel_id)
            .order_by(GlossaryEntry.tier, GlossaryEntry.category, GlossaryEntry.source_term)
        )

        try:
            async with self._session_factory() as session:
                result = await session.execute(stmt)
                entries = result.scalars().all()
                rows = [
                    GlossaryRow(
                        entry_id=e.id,
                        source_term=e.source_term,
                        target_term=e.target_term,
                        category=e.category,
                        tier=e.tier,
                        pinyin=e.pinyin,
                        context_note=e.context_note,
                        locked=e.locked,
                        confidence=e.confidence,
                        extraction_stage=e.extraction_stage,
                        extraction_provider=e.extraction_provider,
                        extraction_model=e.extraction_model,
                    )
                    for e in entries
                ]
        except Exception:
            logger.exception("Failed to refresh GlossaryModel for novel %s", self._novel_id)
            return

        self.beginResetModel()
        self._rows = rows
        self._conflict_ids.clear()
        self.endResetModel()

    async def add_entry(self, novel_id: int, source_term: str, target_term: str) -> None:
        source_term = source_term.strip()
        target_term = target_term.strip()
        if not source_term or not target_term:
            return

        async with self._session_factory() as session:
            entry = GlossaryEntry(
                novel_id=novel_id,
                source_term=source_term,
                target_term=target_term,
                category=GlossaryCategory.OTHER,
                tier=2,
                pinyin="",
                context_note="",
                locked=False,
                confidence=1.0,
            )
            session.add(entry)
            await session.commit()

        await self.refresh(novel_id)

    async def delete_entries(self, entry_ids: list[int]) -> int:
        ids = [i for i in entry_ids if i is not None]
        if not ids:
            return 0

        deleted = 0
        async with self._session_factory() as session:
            for entry_id in ids:
                entry = await session.get(GlossaryEntry, entry_id)
                if entry:
                    await session.delete(entry)
                    deleted += 1
            await session.commit()

        if self._novel_id is not None:
            await self.refresh(self._novel_id)
        return deleted

    async def set_locked(self, entry_ids: list[int], locked: bool) -> int:
        ids = [i for i in entry_ids if i is not None]
        if not ids:
            return 0

        changed = 0
        async with self._session_factory() as session:
            for entry_id in ids:
                entry = await session.get(GlossaryEntry, entry_id)
                if entry and entry.locked != locked:
                    entry.locked = locked
                    changed += 1
            await session.commit()

        if self._novel_id is not None:
            await self.refresh(self._novel_id)
        return changed

    async def merge_entries(self, entry_ids: list[int]) -> int:
        ids = [i for i in entry_ids if i is not None]
        if not ids:
            return 0

        merged = 0
        async with self._session_factory() as session:
            entries: list[GlossaryEntry] = []
            for entry_id in ids:
                entry = await session.get(GlossaryEntry, entry_id)
                if entry:
                    entries.append(entry)

            grouped: dict[str, list[GlossaryEntry]] = defaultdict(list)
            for entry in entries:
                grouped[entry.source_term].append(entry)

            for group in grouped.values():
                if len(group) < 2:
                    continue
                group.sort(key=lambda e: e.confidence, reverse=True)
                keeper = group[0]
                for duplicate in group[1:]:
                    if duplicate.locked:
                        continue
                    aliases = list(keeper.aliases or [])
                    if duplicate.target_term and duplicate.target_term != keeper.target_term:
                        aliases.append(duplicate.target_term)
                    keeper.aliases = list(dict.fromkeys(aliases))
                    await session.delete(duplicate)
                    merged += 1

            await session.commit()

        if self._novel_id is not None:
            await self.refresh(self._novel_id)
        return merged

    async def upsert_entries(self, novel_id: int, records: list[dict]) -> tuple[int, int]:
        added = 0
        updated = 0

        async with self._session_factory() as session:
            for record in records:
                source = str(record.get("source_term", "")).strip()
                target = str(record.get("target_term", "")).strip()
                if not source or not target:
                    continue

                existing_result = await session.execute(
                    select(GlossaryEntry).where(
                        GlossaryEntry.novel_id == novel_id,
                        GlossaryEntry.source_term == source,
                    )
                )
                existing = existing_result.scalar_one_or_none()

                category_value = str(record.get("category", "other")).strip().lower()
                try:
                    category = GlossaryCategory(category_value)
                except ValueError:
                    category = GlossaryCategory.OTHER

                tier = int(record.get("tier", 2) or 2)
                tier = min(max(tier, 1), 3)

                locked = bool(record.get("locked", False))
                confidence = float(record.get("confidence", 1.0) or 1.0)
                extraction_stage = str(record.get("extraction_stage", ""))
                extraction_provider = str(record.get("extraction_provider", ""))
                extraction_model = str(record.get("extraction_model", ""))

                if existing:
                    existing.target_term = target
                    existing.category = category
                    existing.tier = tier
                    existing.pinyin = str(record.get("pinyin", ""))
                    existing.context_note = str(record.get("context_note", ""))
                    existing.locked = locked
                    existing.confidence = confidence
                    if "extraction_stage" in record:
                        existing.extraction_stage = extraction_stage
                    if "extraction_provider" in record:
                        existing.extraction_provider = extraction_provider
                    if "extraction_model" in record:
                        existing.extraction_model = extraction_model
                    updated += 1
                else:
                    session.add(
                        GlossaryEntry(
                            novel_id=novel_id,
                            source_term=source,
                            target_term=target,
                            category=category,
                            tier=tier,
                            pinyin=str(record.get("pinyin", "")),
                            context_note=str(record.get("context_note", "")),
                            locked=locked,
                            confidence=confidence,
                            auto_extracted=False,
                            extraction_stage=extraction_stage,
                            extraction_provider=extraction_provider,
                            extraction_model=extraction_model,
                        )
                    )
                    added += 1

            await session.commit()

        await self.refresh(novel_id)
        return added, updated


class GlossaryFilterProxyModel(QSortFilterProxyModel):
    """Filter wrapper for glossary search/category/tier/locked-only."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._search = ""
        self._category = ""
        self._tier: int | None = None
        self._locked_only = False

    def set_search_text(self, text: str) -> None:
        self._search = text.strip().lower()
        self.invalidateFilter()

    def set_category(self, category: str | None) -> None:
        self._category = (category or "").strip().lower()
        self.invalidateFilter()

    def set_tier(self, tier: int | None) -> None:
        self._tier = tier
        self.invalidateFilter()

    def set_locked_only(self, locked_only: bool) -> None:
        self._locked_only = locked_only
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:  # noqa: N802
        model = self.sourceModel()
        if not isinstance(model, GlossaryModel):
            return True

        row = model.row_at(source_row)
        if row is None:
            return False

        if self._locked_only and not row.locked:
            return False

        if self._category and self._category != "all" and row.category.value != self._category:
            return False

        if self._tier is not None and row.tier != self._tier:
            return False

        if self._search:
            haystack = " ".join(
                [
                    row.source_term,
                    row.target_term,
                    row.pinyin,
                    row.context_note,
                    row.category.value,
                    row.extraction_stage,
                    row.extraction_provider,
                    row.extraction_model,
                ]
            ).lower()
            if self._search not in haystack:
                return False

        return True
