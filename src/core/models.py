"""ORM models for JDEngine translation engine."""

import enum
from datetime import datetime, timezone

from sqlalchemy import Enum, ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import JSON


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


# --- Enums ---


class NovelStatus(str, enum.Enum):
    PENDING = "pending"
    INGESTING = "ingesting"
    TRANSLATING = "translating"
    PAUSED = "paused"
    COMPLETE = "complete"


class ChapterStatus(str, enum.Enum):
    PENDING = "pending"
    SCRAPED = "scraped"
    TRANSLATING = "translating"
    TRANSLATED = "translated"
    REVIEW = "review"
    EXPORTED = "exported"
    ERROR = "error"
    SKIPPED = "skipped"


class GlossaryCategory(str, enum.Enum):
    CHARACTER = "character"
    PLACE = "place"
    TECHNIQUE = "technique"
    RANK = "rank"
    ARTIFACT = "artifact"
    FACTION = "faction"
    CULTIVATION = "cultivation"
    OTHER = "other"


class PostprocessRunStatus(str, enum.Enum):
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"


class IssueStatus(str, enum.Enum):
    OPEN = "open"
    RESOLVED = "resolved"
    BLOCKED = "blocked"


class RepairAttemptStatus(str, enum.Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


# --- Models ---


class Novel(Base):
    __tablename__ = "novels"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(500))
    original_title: Mapped[str] = mapped_column(String(500), default="")
    source_url: Mapped[str] = mapped_column(String(1000), default="")
    source_site: Mapped[str] = mapped_column(String(100), default="local")
    author: Mapped[str] = mapped_column(String(200), default="")
    author_romanized: Mapped[str] = mapped_column(String(200), default="")
    total_chapters: Mapped[int] = mapped_column(default=0)
    status: Mapped[NovelStatus] = mapped_column(Enum(NovelStatus), default=NovelStatus.PENDING)
    glossary_version: Mapped[int] = mapped_column(default=0)
    arc_summary: Mapped[str] = mapped_column(Text, default="")
    arc_summary_chapter: Mapped[int] = mapped_column(default=0)  # last chapter included in arc summary
    postprocess_ready: Mapped[bool] = mapped_column(default=False)
    postprocess_last_run_id: Mapped[int] = mapped_column(default=0)
    postprocess_updated_at: Mapped[datetime | None] = mapped_column(default=_utcnow, onupdate=_utcnow)

    # Metadata enrichment fields
    genre_original: Mapped[str] = mapped_column(String(500), default="")
    genre_translated: Mapped[str] = mapped_column(String(500), default="")
    synopsis_original: Mapped[str] = mapped_column(Text, default="")
    synopsis_translated: Mapped[str] = mapped_column(Text, default="")
    cover_url: Mapped[str] = mapped_column(String(1000), default="")
    cover_local_path: Mapped[str] = mapped_column(String(1000), default="")
    word_count: Mapped[int] = mapped_column(default=0)
    completion_status: Mapped[str] = mapped_column(String(50), default="")
    genre_profile: Mapped[str] = mapped_column(String(50), default="")

    created_at: Mapped[datetime] = mapped_column(default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=_utcnow, onupdate=_utcnow)

    chapters: Mapped[list["Chapter"]] = relationship(back_populates="novel", lazy="raise")
    glossary_entries: Mapped[list["GlossaryEntry"]] = relationship(back_populates="novel", lazy="raise")
    arc_summaries: Mapped[list["ArcSummary"]] = relationship(back_populates="novel", lazy="raise")
    postprocess_runs: Mapped[list["PostprocessRun"]] = relationship(back_populates="novel", lazy="raise")
    chapter_quality_issues: Mapped[list["ChapterQualityIssue"]] = relationship(
        back_populates="novel",
        lazy="raise",
    )

    def __repr__(self) -> str:
        return f"<Novel id={self.id} title={self.title!r}>"


class Chapter(Base):
    __tablename__ = "chapters"
    __table_args__ = (
        UniqueConstraint("novel_id", "chapter_number", name="uq_novel_chapter"),
        Index("ix_chapter_novel_status", "novel_id", "status"),
        Index("ix_chapter_novel_number", "novel_id", "chapter_number"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    novel_id: Mapped[int] = mapped_column(ForeignKey("novels.id", ondelete="CASCADE"))
    chapter_number: Mapped[int] = mapped_column()
    source_url: Mapped[str] = mapped_column(String(1000), default="")
    title_original: Mapped[str] = mapped_column(String(500), default="")
    title_translated: Mapped[str] = mapped_column(String(500), default="")

    raw_content: Mapped[str] = mapped_column(Text, default="")
    translated_content: Mapped[str] = mapped_column(Text, default="")
    summary: Mapped[str] = mapped_column(Text, default="")

    status: Mapped[ChapterStatus] = mapped_column(Enum(ChapterStatus), default=ChapterStatus.PENDING)

    # KEPT: Used for cache invalidation — skip re-translation when glossary hasn't changed.
    # Compared against Novel.glossary_version to detect stale translations.
    glossary_version_used: Mapped[int] = mapped_column(default=0)

    retry_count: Mapped[int] = mapped_column(default=0)
    error_message: Mapped[str] = mapped_column(Text, default="")

    token_count_source: Mapped[int] = mapped_column(default=0)
    token_count_target: Mapped[int] = mapped_column(default=0)
    translation_model: Mapped[str] = mapped_column(String(100), default="")
    translation_duration_ms: Mapped[int] = mapped_column(default=0)

    # Phase 2: Cache tracking — DeepSeek prefix cache hit/miss per chapter
    cache_hit_tokens: Mapped[int] = mapped_column(default=0)
    cache_miss_tokens: Mapped[int] = mapped_column(default=0)

    # Phase 2: Cost tracking — USD cost for this chapter's translation
    translation_cost_usd: Mapped[float] = mapped_column(default=0.0)

    # Glossary extraction tracking — skip re-extraction on resume
    glossary_extracted: Mapped[bool] = mapped_column(default=False)
    extraction_error: Mapped[str] = mapped_column(Text, default="")

    # Proofread tracking
    proofread_at: Mapped[datetime | None] = mapped_column(default=None)
    proofread_model: Mapped[str] = mapped_column(String(100), default="")

    created_at: Mapped[datetime] = mapped_column(default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=_utcnow, onupdate=_utcnow)

    novel: Mapped["Novel"] = relationship(back_populates="chapters", lazy="raise")

    def __repr__(self) -> str:
        return f"<Chapter novel_id={self.novel_id} num={self.chapter_number} status={self.status.value}>"


class ArcSummary(Base):
    """Persisted arc-level summaries keyed by chapter boundary."""

    __tablename__ = "arc_summaries"
    __table_args__ = (
        UniqueConstraint("novel_id", "up_to_chapter", name="uq_arc_summary_novel_boundary"),
        Index("ix_arc_summary_novel_up_to", "novel_id", "up_to_chapter"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    novel_id: Mapped[int] = mapped_column(ForeignKey("novels.id", ondelete="CASCADE"))
    up_to_chapter: Mapped[int] = mapped_column(default=0)
    summary: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=_utcnow, onupdate=_utcnow)

    novel: Mapped["Novel"] = relationship(back_populates="arc_summaries", lazy="raise")

    def __repr__(self) -> str:
        return f"<ArcSummary novel_id={self.novel_id} up_to={self.up_to_chapter}>"


class GlossaryEntry(Base):
    __tablename__ = "glossary_entries"
    __table_args__ = (
        Index("ix_glossary_novel_tier", "novel_id", "tier"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    novel_id: Mapped[int] = mapped_column(ForeignKey("novels.id", ondelete="CASCADE"))

    source_term: Mapped[str] = mapped_column(String(200))
    target_term: Mapped[str] = mapped_column(String(200))
    category: Mapped[GlossaryCategory] = mapped_column(
        Enum(GlossaryCategory), default=GlossaryCategory.OTHER
    )
    tier: Mapped[int] = mapped_column(default=2)  # 1=always, 2=keyword, 3=direct
    context_note: Mapped[str] = mapped_column(Text, default="")
    aliases: Mapped[dict | list] = mapped_column(JSON, default=list)
    pinyin: Mapped[str] = mapped_column(String(200), default="")
    first_seen_chapter: Mapped[int] = mapped_column(default=0)

    locked: Mapped[bool] = mapped_column(default=False)
    auto_extracted: Mapped[bool] = mapped_column(default=False)
    confidence: Mapped[float] = mapped_column(default=1.0)
    extraction_stage: Mapped[str] = mapped_column(String(32), default="")
    extraction_provider: Mapped[str] = mapped_column(String(64), default="")
    extraction_model: Mapped[str] = mapped_column(String(160), default="")

    # Quality review metadata
    corpus_frequency: Mapped[int] = mapped_column(default=0)
    reviewed: Mapped[bool] = mapped_column(default=False)
    review_provider: Mapped[str] = mapped_column(String(64), default="")

    created_at: Mapped[datetime] = mapped_column(default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=_utcnow, onupdate=_utcnow)

    novel: Mapped["Novel"] = relationship(back_populates="glossary_entries", lazy="raise")

    def __repr__(self) -> str:
        return f"<GlossaryEntry {self.source_term!r} → {self.target_term!r} tier={self.tier}>"


class RawExtractionTerm(Base):
    """Stage-1 raw extracted terms — persisted before stage-2 refinement."""

    __tablename__ = "raw_extraction_terms"
    __table_args__ = (
        UniqueConstraint("novel_id", "source_term", "chapter_number", name="uq_raw_term_novel_source_ch"),
        Index("ix_raw_term_novel_id", "novel_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    novel_id: Mapped[int] = mapped_column(ForeignKey("novels.id", ondelete="CASCADE"))
    source_term: Mapped[str] = mapped_column(String(200))
    context_zh: Mapped[str] = mapped_column(Text, default="")
    chapter_number: Mapped[int] = mapped_column(default=0)
    extraction_provider: Mapped[str] = mapped_column(String(64), default="")
    extraction_model: Mapped[str] = mapped_column(String(160), default="")

    # Smart extract mode populates these; old two_stage leaves them null
    suggested: Mapped[str | None] = mapped_column(String(200), nullable=True, default=None)
    category_suggested: Mapped[str | None] = mapped_column(String(32), nullable=True, default=None)
    pinyin: Mapped[str | None] = mapped_column(String(200), nullable=True, default=None)
    context_en: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)

    created_at: Mapped[datetime] = mapped_column(default=_utcnow)


# KEPT: Needed for Phase 3.1 re-translation workflow — stores previous translation
# versions so users can compare/revert. Analogous to SillyTavern's message swipes.
class TranslationHistory(Base):
    __tablename__ = "translation_history"

    id: Mapped[int] = mapped_column(primary_key=True)
    chapter_id: Mapped[int] = mapped_column(ForeignKey("chapters.id", ondelete="CASCADE"))
    version: Mapped[int] = mapped_column()
    translated_content: Mapped[str] = mapped_column(Text)
    summary: Mapped[str] = mapped_column(Text, default="")
    translator_model: Mapped[str] = mapped_column(String(100), default="")
    tokens_input: Mapped[int] = mapped_column(default=0)
    tokens_output: Mapped[int] = mapped_column(default=0)
    created_at: Mapped[datetime] = mapped_column(default=_utcnow)


class PostprocessRun(Base):
    __tablename__ = "postprocess_runs"
    __table_args__ = (
        Index("ix_postprocess_runs_novel_id", "novel_id"),
        Index("ix_postprocess_runs_status", "status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    novel_id: Mapped[int] = mapped_column(ForeignKey("novels.id", ondelete="CASCADE"))
    status: Mapped[PostprocessRunStatus] = mapped_column(
        Enum(PostprocessRunStatus),
        default=PostprocessRunStatus.RUNNING,
    )
    mode: Mapped[str] = mapped_column(String(32), default="manual")
    config_json: Mapped[dict | list] = mapped_column(JSON, default=dict)
    metrics_json: Mapped[dict | list] = mapped_column(JSON, default=dict)
    ready_passed: Mapped[bool] = mapped_column(default=False)
    created_by: Mapped[str] = mapped_column(String(64), default="cli")
    started_at: Mapped[datetime] = mapped_column(default=_utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(default=None)

    novel: Mapped["Novel"] = relationship(back_populates="postprocess_runs", lazy="raise")
    issues: Mapped[list["ChapterQualityIssue"]] = relationship(back_populates="run", lazy="raise")
    attempts: Mapped[list["ChapterRepairAttempt"]] = relationship(back_populates="run", lazy="raise")


class ChapterQualityIssue(Base):
    __tablename__ = "chapter_quality_issues"
    __table_args__ = (
        UniqueConstraint("novel_id", "chapter_id", "issue_type", name="uq_issue_novel_chapter_type"),
        Index("ix_issue_novel_status", "novel_id", "status"),
        Index("ix_issue_run_id", "run_id"),
        Index("ix_issue_chapter_id", "chapter_id"),
        Index("ix_issue_blocking", "novel_id", "blocking"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("postprocess_runs.id", ondelete="SET NULL"), nullable=True)
    novel_id: Mapped[int] = mapped_column(ForeignKey("novels.id", ondelete="CASCADE"))
    chapter_id: Mapped[int] = mapped_column(ForeignKey("chapters.id", ondelete="CASCADE"))
    chapter_number: Mapped[int] = mapped_column(default=0)
    issue_type: Mapped[str] = mapped_column(String(80))
    severity: Mapped[str] = mapped_column(String(24), default="medium")
    action_type: Mapped[str] = mapped_column(String(40), default="manual_review")
    status: Mapped[IssueStatus] = mapped_column(Enum(IssueStatus), default=IssueStatus.OPEN)
    blocking: Mapped[bool] = mapped_column(default=True)
    details_json: Mapped[dict | list] = mapped_column(JSON, default=dict)
    first_seen_at: Mapped[datetime] = mapped_column(default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=_utcnow, onupdate=_utcnow)

    run: Mapped["PostprocessRun"] = relationship(back_populates="issues", lazy="raise")
    novel: Mapped["Novel"] = relationship(back_populates="chapter_quality_issues", lazy="raise")
    attempts: Mapped[list["ChapterRepairAttempt"]] = relationship(back_populates="issue", lazy="raise")


class ChapterRepairAttempt(Base):
    __tablename__ = "chapter_repair_attempts"
    __table_args__ = (
        Index("ix_repair_attempt_run_status", "run_id", "status"),
        Index("ix_repair_attempt_chapter_status", "chapter_id", "status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("postprocess_runs.id", ondelete="CASCADE"))
    issue_id: Mapped[int | None] = mapped_column(
        ForeignKey("chapter_quality_issues.id", ondelete="SET NULL"),
        nullable=True,
    )
    chapter_id: Mapped[int] = mapped_column(ForeignKey("chapters.id", ondelete="CASCADE"))
    provider_profile: Mapped[str] = mapped_column(String(64), default="")
    strategy: Mapped[str] = mapped_column(String(40), default="full_rerun")
    status: Mapped[RepairAttemptStatus] = mapped_column(
        Enum(RepairAttemptStatus),
        default=RepairAttemptStatus.QUEUED,
    )
    tokens_in: Mapped[int] = mapped_column(default=0)
    tokens_out: Mapped[int] = mapped_column(default=0)
    duration_ms: Mapped[int] = mapped_column(default=0)
    error_message: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=_utcnow)

    run: Mapped["PostprocessRun"] = relationship(back_populates="attempts", lazy="raise")
    issue: Mapped["ChapterQualityIssue"] = relationship(back_populates="attempts", lazy="raise")
