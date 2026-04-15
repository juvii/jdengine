"""Analytics overview widget with metric summary cards and status progress bar.

Displays aggregate metrics for the selected novel: cost, tokens, speed,
cache efficiency, progress breakdown, and glossary stats.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import Chapter, ChapterStatus, GlossaryEntry, Novel
from src.ui.bridge import AsyncBridge
from src.ui.widgets.base import MetricDisplay, StyledCard

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class NovelMetrics:
    """Aggregate metrics for a single novel."""

    total_chapters: int = 0
    translated: int = 0
    scraped: int = 0
    translating: int = 0
    error: int = 0
    skipped: int = 0
    pending: int = 0

    total_cost: float = 0.0
    avg_cost: float = 0.0

    tokens_in: int = 0
    tokens_out: int = 0

    total_duration_ms: int = 0
    avg_duration_ms: float = 0.0

    cache_hits: int = 0
    cache_misses: int = 0
    cache_hit_rate: float = 0.0
    cache_savings: float = 0.0

    glossary_count: int = 0
    glossary_tier1: int = 0
    glossary_tier2: int = 0
    glossary_tier3: int = 0


# Status → (color_dark, color_light)
_STATUS_COLORS = {
    "pending":     ("#555555", "#bdbdbd"),
    "scraped":     ("#666666", "#9e9e9e"),
    "translating": ("#4a9eff", "#1976d2"),
    "translated":  ("#4caf50", "#2e7d32"),
    "review":      ("#ab47bc", "#7b1fa2"),
    "exported":    ("#4caf50", "#2e7d32"),
    "error":       ("#f44336", "#c62828"),
    "skipped":     ("#333333", "#bdbdbd"),
}


class StatusProgressBar(QWidget):
    """Custom-painted progress bar showing chapter status breakdown by color."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumHeight(24)
        self.setMaximumHeight(24)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._segments: list[tuple[str, int]] = []  # (status, count)
        self._total: int = 0
        self._is_dark: bool = True

    def set_dark_mode(self, is_dark: bool) -> None:
        self._is_dark = is_dark
        self.update()

    def set_data(self, segments: list[tuple[str, int]], total: int) -> None:
        self._segments = segments
        self._total = total
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        if self._total <= 0:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w = self.width()
        h = self.height()
        radius = 6.0

        # Draw background
        bg = QColor("#2a2a3c" if self._is_dark else "#e6e9ef")
        painter.setPen(Qt.NoPen)
        painter.setBrush(bg)
        painter.drawRoundedRect(QRectF(0, 0, w, h), radius, radius)

        # Draw segments left to right
        x = 0.0
        for status, count in self._segments:
            if count <= 0:
                continue
            seg_w = (count / self._total) * w
            color_pair = _STATUS_COLORS.get(status, _STATUS_COLORS["pending"])
            color = QColor(color_pair[0] if self._is_dark else color_pair[1])
            painter.setBrush(color)

            # Clip to rounded rect by using full rect for interior segments
            rect = QRectF(x, 0, seg_w, h)
            if x == 0:
                # First segment: round left corners
                painter.drawRoundedRect(rect, radius, radius)
                # Fill right corners
                painter.drawRect(QRectF(x + seg_w - radius, 0, radius, h))
            elif x + seg_w >= w - 0.5:
                # Last segment: round right corners
                painter.drawRoundedRect(rect, radius, radius)
                # Fill left corners
                painter.drawRect(QRectF(x, 0, radius, h))
            else:
                painter.drawRect(rect)

            x += seg_w

        # Draw percentage text
        if self._total > 0:
            done = sum(c for s, c in self._segments if s in ("translated", "exported"))
            pct = done / self._total * 100
            text = f"{done}/{self._total} ({pct:.0f}%)"
            painter.setPen(QPen(QColor("#e0e0e0" if self._is_dark else "#212121")))
            font = painter.font()
            font.setPixelSize(11)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            painter.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, text)

        painter.end()


class AnalyticsOverview(QWidget):
    """Summary metric cards and status progress for the selected novel."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        bridge: AsyncBridge,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._session_factory = session_factory
        self._novel_id: int | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # --- Status progress bar ---
        self.progress_bar = StatusProgressBar(self)
        layout.addWidget(self.progress_bar)

        # --- Metric cards row ---
        cards_row = QHBoxLayout()
        cards_row.setSpacing(12)

        self.cost_card = self._make_card("Cost")
        self.cost_metric = MetricDisplay("Total Cost", "$0.0000")
        self.cost_avg = QLabel("avg: —")
        self.cost_avg.setObjectName("secondary")
        self.cost_card.content_layout.addWidget(self.cost_metric)
        self.cost_card.content_layout.addWidget(self.cost_avg)
        cards_row.addWidget(self.cost_card)

        self.tokens_card = self._make_card("Tokens")
        self.tokens_metric = MetricDisplay("Input / Output", "—")
        self.tokens_card.content_layout.addWidget(self.tokens_metric)
        cards_row.addWidget(self.tokens_card)

        self.speed_card = self._make_card("Speed")
        self.speed_metric = MetricDisplay("Avg / Chapter", "—")
        self.speed_total = QLabel("total: —")
        self.speed_total.setObjectName("secondary")
        self.speed_card.content_layout.addWidget(self.speed_metric)
        self.speed_card.content_layout.addWidget(self.speed_total)
        cards_row.addWidget(self.speed_card)

        self.cache_card = self._make_card("Cache")
        self.cache_metric = MetricDisplay("Hit Rate", "—")
        self.cache_savings = QLabel("savings: —")
        self.cache_savings.setObjectName("secondary")
        self.cache_card.content_layout.addWidget(self.cache_metric)
        self.cache_card.content_layout.addWidget(self.cache_savings)
        cards_row.addWidget(self.cache_card)

        self.progress_card = self._make_card("Progress")
        self.progress_metric = MetricDisplay("Chapters", "0/0")
        self.progress_breakdown = QLabel("")
        self.progress_breakdown.setObjectName("secondary")
        self.progress_breakdown.setWordWrap(True)
        self.progress_card.content_layout.addWidget(self.progress_metric)
        self.progress_card.content_layout.addWidget(self.progress_breakdown)
        cards_row.addWidget(self.progress_card)

        self.glossary_card = self._make_card("Glossary")
        self.glossary_metric = MetricDisplay("Terms", "0")
        self.glossary_tiers = QLabel("")
        self.glossary_tiers.setObjectName("secondary")
        self.glossary_card.content_layout.addWidget(self.glossary_metric)
        self.glossary_card.content_layout.addWidget(self.glossary_tiers)
        cards_row.addWidget(self.glossary_card)

        layout.addLayout(cards_row)

        # --- Wire bridge for live refresh ---
        bridge.pipeline_progress.connect(self._on_pipeline_event)
        bridge.pipeline_complete.connect(self._on_pipeline_event_simple)
        bridge.chapter_translated.connect(self._on_pipeline_event_simple)
        bridge.glossary_updated.connect(self._on_pipeline_event_simple)

    def _make_card(self, title: str) -> StyledCard:
        card = StyledCard(title, self)
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        return card

    def set_dark_mode(self, is_dark: bool) -> None:
        self.progress_bar.set_dark_mode(is_dark)

    def set_novel(self, novel_id: int | None) -> None:
        self._novel_id = novel_id
        if novel_id is not None:
            asyncio.create_task(self._load_metrics(novel_id))
        else:
            self._clear()

    def _on_pipeline_event(self, novel_id: int, *_args) -> None:
        if novel_id == self._novel_id:
            asyncio.create_task(self._load_metrics(novel_id))

    def _on_pipeline_event_simple(self, novel_id: int, *_args) -> None:
        if novel_id == self._novel_id:
            asyncio.create_task(self._load_metrics(novel_id))

    async def _load_metrics(self, novel_id: int) -> None:
        m = NovelMetrics()

        try:
            async with self._session_factory() as session:
                # Chapter aggregates
                stmt = select(Chapter).where(Chapter.novel_id == novel_id)
                result = await session.execute(stmt)
                chapters = result.scalars().all()

                novel = await session.get(Novel, novel_id)
                m.total_chapters = novel.total_chapters if novel else 0

                translated_statuses = {ChapterStatus.TRANSLATED, ChapterStatus.EXPORTED}
                for ch in chapters:
                    status = ch.status
                    if status in translated_statuses:
                        m.translated += 1
                    elif status == ChapterStatus.SCRAPED:
                        m.scraped += 1
                    elif status == ChapterStatus.TRANSLATING:
                        m.translating += 1
                    elif status == ChapterStatus.ERROR:
                        m.error += 1
                    elif status == ChapterStatus.SKIPPED:
                        m.skipped += 1
                    else:
                        m.pending += 1

                    m.total_cost += ch.translation_cost_usd
                    m.tokens_in += ch.token_count_source
                    m.tokens_out += ch.token_count_target
                    m.total_duration_ms += ch.translation_duration_ms
                    m.cache_hits += ch.cache_hit_tokens
                    m.cache_misses += ch.cache_miss_tokens

                done = m.translated
                if done > 0:
                    m.avg_cost = m.total_cost / done
                    m.avg_duration_ms = m.total_duration_ms / done

                total_cache = m.cache_hits + m.cache_misses
                if total_cache > 0:
                    m.cache_hit_rate = m.cache_hits / total_cache
                    # DeepSeek cache pricing: hits are ~90% cheaper
                    m.cache_savings = m.cache_hits * 0.0000001 * 0.9

                # Glossary counts
                g_stmt = (
                    select(
                        func.count(GlossaryEntry.id).label("total"),
                        func.sum(func.iif(GlossaryEntry.tier == 1, 1, 0)).label("t1"),
                        func.sum(func.iif(GlossaryEntry.tier == 2, 1, 0)).label("t2"),
                        func.sum(func.iif(GlossaryEntry.tier == 3, 1, 0)).label("t3"),
                    )
                    .where(GlossaryEntry.novel_id == novel_id)
                )
                g_result = await session.execute(g_stmt)
                g_row = g_result.one_or_none()
                if g_row:
                    m.glossary_count = int(g_row.total or 0)
                    m.glossary_tier1 = int(g_row.t1 or 0)
                    m.glossary_tier2 = int(g_row.t2 or 0)
                    m.glossary_tier3 = int(g_row.t3 or 0)

        except Exception:
            logger.exception("Failed to load analytics for novel %s", novel_id)
            return

        self._apply_metrics(m)

    def _apply_metrics(self, m: NovelMetrics) -> None:
        # Progress bar
        segments = [
            ("translated", m.translated),
            ("translating", m.translating),
            ("scraped", m.scraped),
            ("error", m.error),
            ("skipped", m.skipped),
            ("pending", m.pending),
        ]
        self.progress_bar.set_data(segments, m.total_chapters)

        # Cost
        self.cost_metric.set_value(f"${m.total_cost:.4f}")
        self.cost_avg.setText(f"avg: ${m.avg_cost:.4f}/ch" if m.avg_cost > 0 else "avg: —")

        # Tokens
        def _fmt_tokens(n: int) -> str:
            if n >= 1_000_000:
                return f"{n / 1_000_000:.1f}M"
            if n >= 1_000:
                return f"{n / 1_000:.1f}K"
            return str(n)

        self.tokens_metric.set_value(f"{_fmt_tokens(m.tokens_in)} / {_fmt_tokens(m.tokens_out)}")

        # Speed
        if m.avg_duration_ms > 0:
            self.speed_metric.set_value(f"{m.avg_duration_ms / 1000:.1f}s")
        else:
            self.speed_metric.set_value("—")

        total_min = m.total_duration_ms / 60_000
        if total_min >= 60:
            self.speed_total.setText(f"total: {total_min / 60:.1f}h")
        elif total_min > 0:
            self.speed_total.setText(f"total: {total_min:.1f}m")
        else:
            self.speed_total.setText("total: —")

        # Cache
        if m.cache_hit_rate > 0:
            self.cache_metric.set_value(f"{m.cache_hit_rate * 100:.1f}%")
            self.cache_savings.setText(f"savings: ~${m.cache_savings:.4f}")
        else:
            self.cache_metric.set_value("—")
            self.cache_savings.setText("savings: —")

        # Progress
        pct = (m.translated / m.total_chapters * 100) if m.total_chapters > 0 else 0
        self.progress_metric.set_value(f"{m.translated}/{m.total_chapters}")
        parts = []
        if m.error > 0:
            parts.append(f"{m.error} errors")
        if m.translating > 0:
            parts.append(f"{m.translating} active")
        if m.scraped > 0:
            parts.append(f"{m.scraped} queued")
        self.progress_breakdown.setText(" · ".join(parts) if parts else f"{pct:.0f}% complete")

        # Glossary
        self.glossary_metric.set_value(str(m.glossary_count))
        self.glossary_tiers.setText(
            f"T1: {m.glossary_tier1} · T2: {m.glossary_tier2} · T3: {m.glossary_tier3}"
        )

    def _clear(self) -> None:
        self.progress_bar.set_data([], 0)
        self.cost_metric.set_value("$0.0000")
        self.cost_avg.setText("avg: —")
        self.tokens_metric.set_value("—")
        self.speed_metric.set_value("—")
        self.speed_total.setText("total: —")
        self.cache_metric.set_value("—")
        self.cache_savings.setText("savings: —")
        self.progress_metric.set_value("0/0")
        self.progress_breakdown.setText("")
        self.glossary_metric.set_value("0")
        self.glossary_tiers.setText("")
