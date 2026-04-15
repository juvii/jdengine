"""Post-processing and preparation engine.

Runs scan -> code-fix -> rerun -> verify -> gate workflows,
with DB-persisted issue/attempt state for CLI and GUI.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.config import JDEngineConfig
from src.core.events import (
    POSTPROCESS_COMPLETE,
    POSTPROCESS_ERROR,
    POSTPROCESS_ISSUES_UPDATED,
    POSTPROCESS_PROGRESS,
    POSTPROCESS_RERUN_RESULT,
    POSTPROCESS_RERUN_STARTED,
    POSTPROCESS_STARTED,
    bus,
)
from src.core.models import (
    Chapter,
    ChapterQualityIssue,
    ChapterRepairAttempt,
    ChapterStatus,
    GlossaryEntry,
    IssueStatus,
    Novel,
    PostprocessRun,
    PostprocessRunStatus,
    RepairAttemptStatus,
    TranslationHistory,
)
from src.engine.rate_limit import DualRateLimiter
from src.engine.workers import TranslationWorker
from src.modules.glossary.prompt_builder import CJKFragment
from src.modules.glossary.scanner import GlossaryScanner
from src.modules.llm.openai_compat import OpenAICompatibleLLM
from src.modules.llm.response_sanitizer import unwrap_json_like_translation
from src.modules.postprocess.analyzer import (
    audit_chapters_parallel,
    find_duplicate_chapter_groups,
)
from src.modules.postprocess.title_tools import (
    choose_display_number,
    extract_original_title_number,
    rewrite_original_title_number,
    rewrite_translated_title_number,
)

logger = logging.getLogger(__name__)

_TRANS_NUM_RE = re.compile(r"^\s*(?:chapter|ch\.?)\s*(\d+)\b", re.IGNORECASE)
_ORIG_TITLE_SUFFIX_RE = re.compile(r"^\s*第\s*[零一二三四五六七八九十百千万〇两\d]+\s*[章节回]\s*(.*)$")
_TRANS_TITLE_PREFIX_RE = re.compile(
    r"^\s*(?:chapter|ch\.?)\s*\d+\s*[:：\-—]?\s*",
    re.IGNORECASE,
)
_CACHE_FILE_RE = re.compile(r"^ch-(\d+)_")
_CACHE_YAML_TITLE_RE = re.compile(r'^title:\s*"(.+)"\s*$')
_CACHE_HEADING_RE = re.compile(r"^#\s+(Chapter\s+\d+.*)$", re.IGNORECASE)


@dataclass(slots=True)
class IssueCandidate:
    chapter_id: int
    chapter_number: int
    issue_type: str
    severity: str
    action_type: str
    blocking: bool
    details: dict[str, Any]
    status: IssueStatus = IssueStatus.OPEN


@dataclass
class CleanupProposal:
    """A single LLM-proposed CJK replacement for preview/review."""

    global_index: int  # 1-based index into all_frags
    chapter_id: int
    chapter_number: int
    fragment: str  # CJK text
    context_before: str
    context_after: str
    field: str  # "body" or "summary"
    position: int
    proposed_english: str  # LLM suggestion; editable in dialog
    warning: str | None = None  # validation warning; dialog shows yellow + unchecked


@dataclass
class CleanupProposalSet:
    """All proposed replacements from a single LLM cleanup run."""

    novel_id: int
    run_id: int
    proposals: list[CleanupProposal]
    all_frags: list[CJKFragment]
    chapter_frag_slices: dict[int, tuple[int, int]]  # chapter_id -> (start, end)
    issue_by_chapter: dict[int, int]  # chapter_id -> issue_id
    chapters: dict[int, dict] = field(default_factory=dict)  # chapter_id -> {translated_content, summary}
    all_sents: list = field(default_factory=list)  # CJKSentence objects
    chapter_sent_slices: dict[int, tuple[int, int]] = field(default_factory=dict)


_SEVERITY_RANK = {
    "critical": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
}


_ISSUE_POLICY: dict[str, tuple[str, str, bool, IssueStatus]] = {
    "source_tiny_or_title_only": ("critical", "quarantine", True, IssueStatus.BLOCKED),
    "title_number_mismatch": ("high", "code_fix", True, IssueStatus.OPEN),
    "source_title_number_mismatch": ("medium", "code_fix", False, IssueStatus.OPEN),
    "translated_title_number_mismatch": ("medium", "code_fix", False, IssueStatus.OPEN),
    "json_like_output": ("high", "local_rerun", True, IssueStatus.OPEN),
    "possible_model_refusal": ("critical", "local_rerun", True, IssueStatus.OPEN),
    "empty_translation": ("critical", "local_rerun", True, IssueStatus.OPEN),
    "ratio_extreme": ("high", "local_rerun", True, IssueStatus.OPEN),
    "stray_cjk": ("medium", "llm_cleanup", True, IssueStatus.OPEN),
    "duplicate_translation": ("low", "manual_review", False, IssueStatus.OPEN),
}

_RERUN_ISSUE_TYPES = {
    "json_like_output",
    "possible_model_refusal",
    "empty_translation",
    "ratio_extreme",
}

_SCANNED_ISSUE_TYPES = {
    "source_tiny_or_title_only",
    "title_number_mismatch",
    "source_title_number_mismatch",
    "translated_title_number_mismatch",
    "json_like_output",
    "possible_model_refusal",
    "empty_translation",
    "ratio_extreme",
    "stray_cjk",
    "duplicate_translation",
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


_PROOFREAD_ARTIFACT_RE = re.compile(
    r"^\s*\[CHAPTER\s+\d+\].*$|"
    r"^\s*Title:.*$|"
    r"^\s*</?chapter>\s*$|"
    r"^\s*</?translated>\s*$|"
    r"^\s*</?source>\s*$",
    re.MULTILINE,
)


def _strip_proofread_artifacts(text: str) -> str:
    """Remove prompt structure artifacts the model may have echoed back."""
    cleaned = _PROOFREAD_ARTIFACT_RE.sub("", text)
    # Collapse runs of blank lines left by removals (max 2 consecutive)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


class PostprocessEngine:
    """Coordinates postprocess lifecycle with persistent state."""

    def __init__(self, config: JDEngineConfig, session_factory: async_sessionmaker[AsyncSession]):
        self.config = config
        self.session_factory = session_factory

    async def _discover_provider_model(self, base_url: str, api_key: str) -> str:
        """Detect first model id from a local OpenAI-compatible /v1/models endpoint."""
        url = (base_url or "").strip().rstrip("/")
        if not url:
            raise ValueError("Provider base_url is empty")
        parsed = urlparse(url)
        if parsed.path.endswith("/v1"):
            models_url = f"{url}/models"
        else:
            models_url = f"{url}/v1/models"

        headers = {}
        key = (api_key or "").strip()
        if key:
            headers["Authorization"] = f"Bearer {key}"

        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(models_url, headers=headers)
            response.raise_for_status()
            payload = response.json()

        candidates: list[str] = []
        data_rows = payload.get("data")
        if isinstance(data_rows, list):
            for row in data_rows:
                if isinstance(row, dict):
                    model_id = row.get("id") or row.get("model") or row.get("name")
                    if isinstance(model_id, str) and model_id.strip():
                        candidates.append(model_id.strip())
        model_rows = payload.get("models")
        if isinstance(model_rows, list):
            for row in model_rows:
                if isinstance(row, dict):
                    model_id = row.get("id") or row.get("model") or row.get("name")
                    if isinstance(model_id, str) and model_id.strip():
                        candidates.append(model_id.strip())

        if not candidates:
            raise ValueError(f"No model ids returned by {models_url}")
        return candidates[0]

    async def _create_llm(self, provider_profile: str) -> OpenAICompatibleLLM:
        provider = self.config.api.get(provider_profile)
        if provider is None:
            raise ValueError(f"Unknown provider profile: {provider_profile}")

        model_name = (provider.model or "").strip()
        if not model_name or model_name.lower() in {"auto", "local-model", "default"}:
            model_name = await self._discover_provider_model(provider.base_url, provider.api_key)
            logger.info(
                "Postprocess: auto-detected model '%s' for provider '%s'",
                model_name,
                provider_profile,
            )

        return OpenAICompatibleLLM(
            base_url=provider.base_url,
            api_key=provider.api_key,
            model=model_name,
            temperature=self.config.translation.temperature,
            max_tokens=self.config.postprocess.local_max_output_tokens,
            frequency_penalty=self.config.translation.frequency_penalty,
        )

    def _create_rate_limiter(self, provider_profile: str) -> DualRateLimiter:
        provider = self.config.api.get(provider_profile)
        if provider is None:
            raise ValueError(f"Unknown provider profile: {provider_profile}")
        return DualRateLimiter(rpm=provider.max_rpm, tpm=provider.max_tpm)

    async def _create_run(
        self,
        novel_id: int,
        *,
        mode: str,
        created_by: str,
        config_json: dict[str, Any],
    ) -> int:
        async with self.session_factory() as session:
            run = PostprocessRun(
                novel_id=novel_id,
                mode=mode,
                created_by=created_by,
                status=PostprocessRunStatus.RUNNING,
                config_json=config_json,
                metrics_json={},
                started_at=_utcnow(),
            )
            session.add(run)
            await session.flush()
            run_id = int(run.id)
            novel = await session.get(Novel, novel_id)
            if novel:
                novel.postprocess_last_run_id = run_id
                novel.postprocess_updated_at = _utcnow()
            await session.commit()
        await bus.emit(POSTPROCESS_STARTED, novel_id=novel_id, run_id=run_id)
        return run_id

    async def _resolve_run_id(self, novel_id: int, run_id: int | None = None) -> int:
        if run_id is not None:
            return run_id

        async with self.session_factory() as session:
            result = await session.execute(
                select(PostprocessRun.id)
                .where(PostprocessRun.novel_id == novel_id)
                .order_by(PostprocessRun.id.desc())
                .limit(1)
            )
            last = result.scalar_one_or_none()
            if last is not None:
                return int(last)

        cfg = {
            "mode": self.config.postprocess.mode,
            "scan_jobs": self.config.postprocess.scan_jobs,
            "scan_chunk_size": self.config.postprocess.scan_chunk_size,
        }
        return await self._create_run(
            novel_id,
            mode=self.config.postprocess.mode,
            created_by="cli",
            config_json=cfg,
        )

    async def _set_run_status(
        self,
        run_id: int,
        status: PostprocessRunStatus,
        *,
        metrics_json: dict[str, Any] | None = None,
        ready_passed: bool | None = None,
    ) -> None:
        async with self.session_factory() as session:
            run = await session.get(PostprocessRun, run_id)
            if run is None:
                return
            run.status = status
            run.finished_at = _utcnow()
            if metrics_json is not None:
                run.metrics_json = metrics_json
            if ready_passed is not None:
                run.ready_passed = ready_passed
            await session.commit()

    @staticmethod
    def _extract_translated_title_number(title_translated: str) -> int | None:
        match = _TRANS_NUM_RE.search((title_translated or "").strip())
        if not match:
            return None
        try:
            return int(match.group(1))
        except ValueError:
            return None

    @staticmethod
    def _sanitize_dir_name(name: str) -> str:
        clean = re.sub(r'[<>:"/\\|?*]', "", (name or "").strip())
        clean = re.sub(r"\s+", "-", clean).lower()
        return clean[:80] or "untitled"

    @staticmethod
    def _extract_cached_subtitle(title_translated: str) -> str:
        text = (title_translated or "").strip().strip('"').strip("'")
        text = _TRANS_TITLE_PREFIX_RE.sub("", text).strip()
        text = re.sub(r"\s+", " ", text)
        return text

    @classmethod
    def _load_cached_titles(cls, cache_dir: Path) -> dict[int, str]:
        titles: dict[int, str] = {}
        if not cache_dir.exists() or not cache_dir.is_dir():
            return titles

        for path in sorted(cache_dir.glob("ch-*.md")):
            match = _CACHE_FILE_RE.match(path.name)
            if not match:
                continue
            chapter_number = int(match.group(1))
            try:
                lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()[:48]
            except OSError:
                continue

            cached_title = ""
            for line in lines:
                yaml_match = _CACHE_YAML_TITLE_RE.match(line.strip())
                if yaml_match:
                    cached_title = yaml_match.group(1).replace('\\"', '"').strip()
                    break
            if not cached_title:
                for line in lines:
                    heading_match = _CACHE_HEADING_RE.match(line.strip())
                    if heading_match:
                        cached_title = heading_match.group(1).strip()
                        break
            if cached_title:
                titles[chapter_number] = cached_title
        return titles

    async def _load_rows(
        self,
        novel_id: int,
        *,
        chapter_ids: set[int] | None = None,
    ) -> list[tuple[int, int, str, str, str, str, str, str]]:
        async with self.session_factory() as session:
            stmt = (
                select(
                    Chapter.id,
                    Chapter.chapter_number,
                    Chapter.status,
                    Chapter.title_original,
                    Chapter.title_translated,
                    Chapter.raw_content,
                    Chapter.translated_content,
                    Chapter.error_message,
                )
                .where(Chapter.novel_id == novel_id)
                .order_by(Chapter.chapter_number.asc())
            )
            if chapter_ids:
                stmt = stmt.where(Chapter.id.in_(chapter_ids))
            result = await session.execute(stmt)
            rows = []
            for row in result.all():
                rows.append(
                    (
                        int(row[0]),
                        int(row[1]),
                        row[2].value if row[2] is not None else "",
                        row[3] or "",
                        row[4] or "",
                        row[5] or "",
                        row[6] or "",
                        row[7] or "",
                    )
                )
            return rows

    def _build_issue_candidates(
        self,
        rows: list[tuple[int, int, str, str, str, str, str, str]],
        reports: list[dict[str, Any]],
        duplicate_groups: list[list[int]],
        *,
        include_duplicates: bool,
    ) -> tuple[list[IssueCandidate], set[str]]:
        candidates: list[IssueCandidate] = []
        scanned_types: set[str] = set()

        by_chapter_num = {row[1]: row for row in rows}

        for report in reports:
            chapter_id = int(report["chapter_id"])
            chapter_number = int(report["chapter_number"])
            issue_flags = set(report.get("issues", []))

            if "tiny_source" in issue_flags or "title_only_source" in issue_flags:
                severity, action, blocking, status = _ISSUE_POLICY["source_tiny_or_title_only"]
                candidates.append(
                    IssueCandidate(
                        chapter_id=chapter_id,
                        chapter_number=chapter_number,
                        issue_type="source_tiny_or_title_only",
                        severity=severity,
                        action_type=action,
                        blocking=blocking,
                        status=status,
                        details={
                            "raw_length": int(report.get("raw_length", 0)),
                            "title_original": report.get("title_original", ""),
                        },
                    )
                )
                scanned_types.add("source_tiny_or_title_only")

            if "empty_translation" in issue_flags:
                severity, action, blocking, status = _ISSUE_POLICY["empty_translation"]
                candidates.append(
                    IssueCandidate(
                        chapter_id=chapter_id,
                        chapter_number=chapter_number,
                        issue_type="empty_translation",
                        severity=severity,
                        action_type=action,
                        blocking=blocking,
                        status=status,
                        details={},
                    )
                )
                scanned_types.add("empty_translation")

            if "short_translation" in issue_flags or "long_translation" in issue_flags:
                severity, action, blocking, status = _ISSUE_POLICY["ratio_extreme"]
                candidates.append(
                    IssueCandidate(
                        chapter_id=chapter_id,
                        chapter_number=chapter_number,
                        issue_type="ratio_extreme",
                        severity=severity,
                        action_type=action,
                        blocking=blocking,
                        status=status,
                        details={
                            "length_ratio": float(report.get("length_ratio", 0.0)),
                            "raw_length": int(report.get("raw_length", 0)),
                            "translated_length": int(report.get("translated_length", 0)),
                        },
                    )
                )
                scanned_types.add("ratio_extreme")

            if "possible_model_refusal" in issue_flags:
                severity, action, blocking, status = _ISSUE_POLICY["possible_model_refusal"]
                candidates.append(
                    IssueCandidate(
                        chapter_id=chapter_id,
                        chapter_number=chapter_number,
                        issue_type="possible_model_refusal",
                        severity=severity,
                        action_type=action,
                        blocking=blocking,
                        status=status,
                        details={},
                    )
                )
                scanned_types.add("possible_model_refusal")

            if "json_like_output" in issue_flags:
                severity, action, blocking, status = _ISSUE_POLICY["json_like_output"]
                candidates.append(
                    IssueCandidate(
                        chapter_id=chapter_id,
                        chapter_number=chapter_number,
                        issue_type="json_like_output",
                        severity=severity,
                        action_type=action,
                        blocking=blocking,
                        status=status,
                        details={},
                    )
                )
                scanned_types.add("json_like_output")

            cjk_count = int(report.get("cjk_count", 0))
            if cjk_count > 0:
                severity, action, blocking, status = _ISSUE_POLICY["stray_cjk"]
                if cjk_count >= 50:
                    severity = "high"
                candidates.append(
                    IssueCandidate(
                        chapter_id=chapter_id,
                        chapter_number=chapter_number,
                        issue_type="stray_cjk",
                        severity=severity,
                        action_type=action,
                        blocking=blocking,
                        status=status,
                        details={
                            "cjk_count": cjk_count,
                            "samples": report.get("cjk_samples", []),
                        },
                    )
                )
                scanned_types.add("stray_cjk")

        for row in rows:
            chapter_id, chapter_number, _status, title_original, title_translated, *_ = row
            original_number = extract_original_title_number(title_original)
            translated_number = self._extract_translated_title_number(title_translated)
            if original_number is not None and original_number != chapter_number:
                severity, action, blocking, status = _ISSUE_POLICY["source_title_number_mismatch"]
                candidates.append(
                    IssueCandidate(
                        chapter_id=chapter_id,
                        chapter_number=chapter_number,
                        issue_type="source_title_number_mismatch",
                        severity=severity,
                        action_type=action,
                        blocking=blocking,
                        status=status,
                        details={
                            "chapter_number": chapter_number,
                            "original_number": original_number,
                            "title_original": title_original,
                        },
                    )
                )
                scanned_types.add("source_title_number_mismatch")

            if translated_number is not None and translated_number != chapter_number:
                severity, action, blocking, status = _ISSUE_POLICY["translated_title_number_mismatch"]
                candidates.append(
                    IssueCandidate(
                        chapter_id=chapter_id,
                        chapter_number=chapter_number,
                        issue_type="translated_title_number_mismatch",
                        severity=severity,
                        action_type=action,
                        blocking=blocking,
                        status=status,
                        details={
                            "chapter_number": chapter_number,
                            "translated_number": translated_number,
                            "title_translated": title_translated,
                        },
                    )
                )
                scanned_types.add("translated_title_number_mismatch")

            if original_number is not None and translated_number is not None and original_number != translated_number:
                severity, action, blocking, status = _ISSUE_POLICY["title_number_mismatch"]
                candidates.append(
                    IssueCandidate(
                        chapter_id=chapter_id,
                        chapter_number=chapter_number,
                        issue_type="title_number_mismatch",
                        severity=severity,
                        action_type=action,
                        blocking=blocking,
                        status=status,
                        details={
                            "original_number": original_number,
                            "translated_number": translated_number,
                            "title_original": title_original,
                            "title_translated": title_translated,
                        },
                    )
                )
                scanned_types.add("title_number_mismatch")

        if include_duplicates:
            for group in duplicate_groups:
                if len(group) < 2:
                    continue
                for chapter_number in group:
                    row = by_chapter_num.get(chapter_number)
                    if row is None:
                        continue
                    severity, action, blocking, status = _ISSUE_POLICY["duplicate_translation"]
                    candidates.append(
                        IssueCandidate(
                            chapter_id=int(row[0]),
                            chapter_number=chapter_number,
                            issue_type="duplicate_translation",
                            severity=severity,
                            action_type=action,
                            blocking=blocking,
                            status=status,
                            details={"group": group},
                        )
                    )
                    scanned_types.add("duplicate_translation")

        # Deduplicate candidates by chapter+type, keeping the highest severity.
        deduped: dict[tuple[int, str], IssueCandidate] = {}
        for candidate in candidates:
            key = (candidate.chapter_id, candidate.issue_type)
            previous = deduped.get(key)
            if previous is None:
                deduped[key] = candidate
                continue
            if _SEVERITY_RANK.get(candidate.severity, 0) >= _SEVERITY_RANK.get(previous.severity, 0):
                deduped[key] = candidate

        return list(deduped.values()), scanned_types

    async def _upsert_issues(
        self,
        session: AsyncSession,
        *,
        run_id: int,
        novel_id: int,
        chapter_scope: set[int] | None,
        candidates: list[IssueCandidate],
        scanned_types: set[str],
    ) -> dict[str, int]:
        issue_stmt = select(ChapterQualityIssue).where(ChapterQualityIssue.novel_id == novel_id)
        if chapter_scope:
            issue_stmt = issue_stmt.where(ChapterQualityIssue.chapter_id.in_(chapter_scope))
        existing_result = await session.execute(issue_stmt)
        existing = list(existing_result.scalars().all())

        by_key = {(item.chapter_id, item.issue_type): item for item in existing}
        active_keys = {(candidate.chapter_id, candidate.issue_type) for candidate in candidates}

        for candidate in candidates:
            key = (candidate.chapter_id, candidate.issue_type)
            current = by_key.get(key)
            if current is None:
                entry = ChapterQualityIssue(
                    run_id=run_id,
                    novel_id=novel_id,
                    chapter_id=candidate.chapter_id,
                    chapter_number=candidate.chapter_number,
                    issue_type=candidate.issue_type,
                    severity=candidate.severity,
                    action_type=candidate.action_type,
                    status=candidate.status,
                    blocking=candidate.blocking,
                    details_json=candidate.details,
                    first_seen_at=_utcnow(),
                    updated_at=_utcnow(),
                )
                session.add(entry)
                continue

            current.run_id = run_id
            current.chapter_number = candidate.chapter_number
            current.severity = candidate.severity
            current.action_type = candidate.action_type
            current.blocking = candidate.blocking
            current.details_json = candidate.details
            if candidate.status == IssueStatus.BLOCKED:
                current.status = IssueStatus.BLOCKED
            else:
                if current.status in {IssueStatus.RESOLVED, IssueStatus.BLOCKED}:
                    current.status = IssueStatus.OPEN
            current.updated_at = _utcnow()

        for entry in existing:
            key = (entry.chapter_id, entry.issue_type)
            if key in active_keys:
                continue
            if entry.issue_type not in scanned_types:
                continue
            if entry.status in {IssueStatus.OPEN, IssueStatus.BLOCKED}:
                entry.status = IssueStatus.RESOLVED
                entry.updated_at = _utcnow()

        await session.flush()

        counts_result = await session.execute(
            select(ChapterQualityIssue.issue_type, func.count())
            .where(
                ChapterQualityIssue.novel_id == novel_id,
                ChapterQualityIssue.status.in_([IssueStatus.OPEN, IssueStatus.BLOCKED]),
            )
            .group_by(ChapterQualityIssue.issue_type)
        )
        counts = {str(row[0]): int(row[1]) for row in counts_result.all()}
        return counts

    async def _count_open_and_blocking(
        self,
        session: AsyncSession,
        novel_id: int,
    ) -> tuple[int, int]:
        open_count_result = await session.execute(
            select(func.count())
            .where(
                ChapterQualityIssue.novel_id == novel_id,
                ChapterQualityIssue.status.in_([IssueStatus.OPEN, IssueStatus.BLOCKED]),
            )
        )
        open_count = int(open_count_result.scalar() or 0)

        blocking_result = await session.execute(
            select(func.count())
            .where(
                ChapterQualityIssue.novel_id == novel_id,
                ChapterQualityIssue.status.in_([IssueStatus.OPEN, IssueStatus.BLOCKED]),
                ChapterQualityIssue.blocking == True,  # noqa: E712
            )
        )
        blocking_count = int(blocking_result.scalar() or 0)

        return open_count, blocking_count

    async def _scan_scope(
        self,
        novel_id: int,
        *,
        run_id: int,
        chapter_ids: set[int] | None,
        include_duplicates: bool,
        min_length_ratio: float,
        max_length_ratio: float,
        min_raw_length_for_ratio: int,
        cjk_sample_limit: int,
        duplicate_min_chars: int,
        jobs: int,
        chunk_size: int,
    ) -> dict[str, Any]:
        rows = await self._load_rows(novel_id, chapter_ids=chapter_ids)
        if not rows:
            return {
                "novel_id": novel_id,
                "run_id": run_id,
                "scanned": 0,
                "issue_counts": {},
                "open_count": 0,
                "blocking_count": 0,
            }

        audit_rows = [(r[0], r[1], r[2], r[3], r[5], r[6], r[7]) for r in rows]
        reports = audit_chapters_parallel(
            audit_rows,
            min_length_ratio=min_length_ratio,
            max_length_ratio=max_length_ratio,
            cjk_sample_limit=cjk_sample_limit,
            min_raw_length_for_ratio=min_raw_length_for_ratio,
            jobs=jobs,
            chunk_size=chunk_size,
        )
        reports.sort(key=lambda item: int(item["chapter_number"]))

        duplicate_groups: list[list[int]] = []
        if include_duplicates:
            duplicate_groups = find_duplicate_chapter_groups(reports, min_chars=duplicate_min_chars)

        candidates, scanned_types = self._build_issue_candidates(
            rows,
            reports,
            duplicate_groups,
            include_duplicates=include_duplicates,
        )

        if include_duplicates:
            scanned_types.update(_SCANNED_ISSUE_TYPES)
        else:
            scanned_types.update(_SCANNED_ISSUE_TYPES - {"duplicate_translation"})

        async with self.session_factory() as session:
            issue_counts = await self._upsert_issues(
                session,
                run_id=run_id,
                novel_id=novel_id,
                chapter_scope=chapter_ids,
                candidates=candidates,
                scanned_types=scanned_types,
            )

            open_count, blocking_count = await self._count_open_and_blocking(session, novel_id)

            run = await session.get(PostprocessRun, run_id)
            if run:
                metrics = dict(run.metrics_json or {})
                metrics.update(
                    {
                        "scanned": len(rows),
                        "issues_detected": len(candidates),
                        "issue_counts": issue_counts,
                        "open_count": open_count,
                        "blocking_count": blocking_count,
                    }
                )
                run.metrics_json = metrics

            novel = await session.get(Novel, novel_id)
            if novel:
                novel.postprocess_last_run_id = run_id
                novel.postprocess_updated_at = _utcnow()

            await session.commit()

        await bus.emit(
            POSTPROCESS_ISSUES_UPDATED,
            novel_id=novel_id,
            run_id=run_id,
            open_count=open_count,
            blocking_count=blocking_count,
        )

        return {
            "novel_id": novel_id,
            "run_id": run_id,
            "scanned": len(rows),
            "issues_detected": len(candidates),
            "issue_counts": issue_counts,
            "open_count": open_count,
            "blocking_count": blocking_count,
            "duplicate_groups": len(duplicate_groups),
        }

    async def scan_novel(
        self,
        novel_id: int,
        *,
        run_id: int | None = None,
        mode: str = "manual",
        created_by: str = "cli",
        min_length_ratio: float = 0.35,
        max_length_ratio: float = 6.0,
        min_raw_length_for_ratio: int = 120,
        cjk_sample_limit: int = 3,
        duplicate_min_chars: int = 240,
        jobs: int | None = None,
        chunk_size: int | None = None,
        finalize_run: bool = True,
    ) -> dict[str, Any]:
        if run_id is None:
            run_cfg = {
                "mode": mode,
                "min_length_ratio": min_length_ratio,
                "max_length_ratio": max_length_ratio,
                "min_raw_length_for_ratio": min_raw_length_for_ratio,
                "cjk_sample_limit": cjk_sample_limit,
                "duplicate_min_chars": duplicate_min_chars,
            }
            run_id = await self._create_run(
                novel_id,
                mode=mode,
                created_by=created_by,
                config_json=run_cfg,
            )

        jobs_final = jobs if jobs is not None else self.config.postprocess.scan_jobs
        chunk_final = chunk_size if chunk_size is not None else self.config.postprocess.scan_chunk_size
        await bus.emit(POSTPROCESS_PROGRESS, novel_id=novel_id, run_id=run_id, stage="scan")

        try:
            result = await self._scan_scope(
                novel_id,
                run_id=run_id,
                chapter_ids=None,
                include_duplicates=True,
                min_length_ratio=min_length_ratio,
                max_length_ratio=max_length_ratio,
                min_raw_length_for_ratio=min_raw_length_for_ratio,
                cjk_sample_limit=cjk_sample_limit,
                duplicate_min_chars=duplicate_min_chars,
                jobs=jobs_final,
                chunk_size=chunk_final,
            )
            if finalize_run:
                await self._set_run_status(run_id, PostprocessRunStatus.COMPLETE)
            return result
        except Exception as exc:
            logger.exception("Postprocess scan failed for novel %d", novel_id)
            await self._set_run_status(run_id, PostprocessRunStatus.FAILED)
            await bus.emit(
                POSTPROCESS_ERROR,
                novel_id=novel_id,
                run_id=run_id,
                error=str(exc),
            )
            raise

    async def apply_code_fixes(
        self,
        novel_id: int,
        *,
        run_id: int | None = None,
        title_mode: str = "source",
        fix_titles: bool = True,
        translated_number_only: bool = False,
        glossary_enforce: bool = False,
        dry_run: bool = False,
        apply_json_unwrap: bool = True,
    ) -> dict[str, Any]:
        run_id = await self._resolve_run_id(novel_id, run_id)
        await bus.emit(POSTPROCESS_PROGRESS, novel_id=novel_id, run_id=run_id, stage="fix")

        stats = {
            "title_updates": 0,
            "glossary_replacements": 0,
            "glossary_chapters_updated": 0,
            "json_unwrap_updates": 0,
            "issues_resolved": 0,
        }

        async with self.session_factory() as session:
            issues_result = await session.execute(
                select(ChapterQualityIssue)
                .where(
                    ChapterQualityIssue.novel_id == novel_id,
                    ChapterQualityIssue.status.in_([IssueStatus.OPEN, IssueStatus.BLOCKED]),
                )
            )
            issues = list(issues_result.scalars().all())

            issues_by_type: dict[str, list[ChapterQualityIssue]] = defaultdict(list)
            for issue in issues:
                issues_by_type[issue.issue_type].append(issue)

            chapter_ids = {issue.chapter_id for issue in issues}
            chapters_by_id: dict[int, Chapter] = {}
            if chapter_ids:
                chapter_result = await session.execute(
                    select(Chapter).where(Chapter.id.in_(chapter_ids))
                )
                chapters_by_id = {ch.id: ch for ch in chapter_result.scalars().all()}

            # Title number normalization
            if fix_titles:
                title_issue_types = {
                    "title_number_mismatch",
                    "source_title_number_mismatch",
                    "translated_title_number_mismatch",
                }
                chapter_to_title_issues: dict[int, list[ChapterQualityIssue]] = defaultdict(list)
                for issue_type in title_issue_types:
                    for issue in issues_by_type.get(issue_type, []):
                        chapter_to_title_issues[issue.chapter_id].append(issue)

                for chapter_id, chapter_issues in chapter_to_title_issues.items():
                    chapter = chapters_by_id.get(chapter_id)
                    if chapter is None:
                        continue
                    target_number = (
                        choose_display_number(chapter.chapter_number, chapter.title_original or "")
                        if title_mode == "source"
                        else chapter.chapter_number
                    )
                    current_original = (chapter.title_original or "").strip()
                    current_translated = (chapter.title_translated or "").strip()

                    rewritten_original = rewrite_original_title_number(current_original, target_number)
                    if translated_number_only:
                        rewritten_translated = f"Chapter {target_number}"
                    else:
                        rewritten_translated = rewrite_translated_title_number(current_translated, target_number)
                    original_changed = rewritten_original != current_original
                    translated_changed = rewritten_translated != current_translated
                    if not original_changed and not translated_changed:
                        continue

                    stats["title_updates"] += int(original_changed) + int(translated_changed)
                    if not dry_run:
                        if original_changed:
                            chapter.title_original = rewritten_original
                        if translated_changed:
                            chapter.title_translated = rewritten_translated

                        post_original_number = extract_original_title_number(chapter.title_original or "")
                        post_translated_number = self._extract_translated_title_number(
                            chapter.title_translated or ""
                        )
                        for issue in chapter_issues:
                            is_resolved = False
                            if issue.issue_type == "source_title_number_mismatch":
                                is_resolved = post_original_number == target_number
                            elif issue.issue_type == "translated_title_number_mismatch":
                                is_resolved = post_translated_number == target_number
                            elif issue.issue_type == "title_number_mismatch":
                                if post_original_number is not None and post_translated_number is not None:
                                    is_resolved = post_original_number == post_translated_number
                            if is_resolved:
                                issue.status = IssueStatus.RESOLVED
                                issue.updated_at = _utcnow()
                                stats["issues_resolved"] += 1

                # Optional hard canonicalization pass for translated titles:
                # force every chapter title_translated to "Chapter N" to eliminate stale subtitle drift.
                if translated_number_only:
                    all_chapters_result = await session.execute(
                        select(Chapter).where(Chapter.novel_id == novel_id)
                    )
                    all_chapters = list(all_chapters_result.scalars().all())
                    for chapter in all_chapters:
                        canonical = f"Chapter {chapter.chapter_number}"
                        current = (chapter.title_translated or "").strip()
                        if current == canonical:
                            continue
                        stats["title_updates"] += 1
                        if not dry_run:
                            chapter.title_translated = canonical

            glossary_entries: list[GlossaryEntry] = []
            if glossary_enforce:
                glossary_result = await session.execute(
                    select(GlossaryEntry).where(GlossaryEntry.novel_id == novel_id)
                )
                glossary_entries = list(glossary_result.scalars().all())

            # Deterministic glossary cleanup for residual CJK.
            if glossary_enforce and glossary_entries:
                for issue in issues_by_type.get("stray_cjk", []):
                    chapter = chapters_by_id.get(issue.chapter_id)
                    if chapter is None:
                        continue

                    old_body = chapter.translated_content or ""
                    old_summary = chapter.summary or ""
                    new_body, body_count = TranslationWorker._glossary_replace_cjk(old_body, glossary_entries)
                    new_summary, summary_count = TranslationWorker._glossary_replace_cjk(old_summary, glossary_entries)
                    replacements = body_count + summary_count
                    if replacements <= 0:
                        continue

                    stats["glossary_replacements"] += replacements
                    stats["glossary_chapters_updated"] += 1

                    if not dry_run:
                        chapter.translated_content = new_body
                        chapter.summary = new_summary
                        if TranslationWorker._count_cjk_chars(f"{new_body}\n{new_summary}") == 0:
                            issue.status = IssueStatus.RESOLVED
                            issue.updated_at = _utcnow()
                            stats["issues_resolved"] += 1

            # Temporary unwrap for JSON-like payload artifacts (issue remains rerun-required).
            if apply_json_unwrap:
                for issue in issues_by_type.get("json_like_output", []):
                    chapter = chapters_by_id.get(issue.chapter_id)
                    if chapter is None:
                        continue
                    body, summary, changed, _mode = unwrap_json_like_translation(chapter.translated_content or "")
                    if not changed or not body:
                        continue
                    stats["json_unwrap_updates"] += 1
                    if not dry_run:
                        chapter.translated_content = body
                        if summary and not (chapter.summary or "").strip():
                            chapter.summary = summary

            if not dry_run:
                await session.commit()

            open_count, blocking_count = await self._count_open_and_blocking(session, novel_id)

        if not dry_run:
            await bus.emit(
                POSTPROCESS_ISSUES_UPDATED,
                novel_id=novel_id,
                run_id=run_id,
                open_count=open_count,
                blocking_count=blocking_count,
            )

        stats.update(
            {
                "novel_id": novel_id,
                "run_id": run_id,
                "dry_run": dry_run,
            }
        )
        return stats

    async def restore_titles_from_export_cache(
        self,
        novel_id: int,
        *,
        run_id: int | None = None,
        cache_dir: str | None = None,
        exclude_chapters: set[int] | None = None,
        translated_only: bool = True,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Restore translated chapter titles from existing markdown export files.

        This avoids expensive full-title retranslation by reusing previously-exported
        chapter titles and only touching chapters not explicitly excluded.
        """
        run_id = await self._resolve_run_id(novel_id, run_id)
        await bus.emit(POSTPROCESS_PROGRESS, novel_id=novel_id, run_id=run_id, stage="restore_titles")

        exclude_set = set(exclude_chapters or set())

        async with self.session_factory() as session:
            novel = await session.get(Novel, novel_id)
            if novel is None:
                raise ValueError(f"Novel {novel_id} not found")

            if cache_dir:
                resolved_cache_dir = Path(cache_dir)
            else:
                output_root = Path(self.config.output.directory)
                resolved_cache_dir = output_root / self._sanitize_dir_name(novel.title or "") / "chapters"

            cached_titles = self._load_cached_titles(resolved_cache_dir)

            chapter_stmt = (
                select(Chapter)
                .where(Chapter.novel_id == novel_id)
                .order_by(Chapter.chapter_number.asc())
            )
            if translated_only:
                chapter_stmt = chapter_stmt.where(Chapter.status == ChapterStatus.TRANSLATED)

            chapter_rows = list((await session.execute(chapter_stmt)).scalars().all())

            stats = {
                "novel_id": novel_id,
                "run_id": run_id,
                "dry_run": dry_run,
                "translated_only": translated_only,
                "cache_dir": str(resolved_cache_dir),
                "cache_titles": len(cached_titles),
                "chapters_scanned": len(chapter_rows),
                "excluded_chapters": len(exclude_set),
                "updated": 0,
                "already_matching": 0,
                "missing_cache": 0,
                "excluded": 0,
                "recoverable_but_excluded": 0,
                "unresolved_without_cache": 0,
                "sample_updated": [],
                "sample_missing_cache": [],
            }

            for chapter in chapter_rows:
                chapter_number = int(chapter.chapter_number)
                if chapter_number in exclude_set:
                    stats["excluded"] += 1
                    if chapter_number in cached_titles:
                        stats["recoverable_but_excluded"] += 1
                    continue

                cached_title = cached_titles.get(chapter_number)
                if not cached_title:
                    stats["missing_cache"] += 1
                    if len(stats["sample_missing_cache"]) < 30:
                        stats["sample_missing_cache"].append(chapter_number)
                    continue

                subtitle = self._extract_cached_subtitle(cached_title)
                restored_title = (
                    f"Chapter {chapter_number}: {subtitle}" if subtitle else f"Chapter {chapter_number}"
                )
                current = (chapter.title_translated or "").strip()
                if restored_title == current:
                    stats["already_matching"] += 1
                    continue

                stats["updated"] += 1
                if len(stats["sample_updated"]) < 30:
                    stats["sample_updated"].append(
                        {
                            "chapter_number": chapter_number,
                            "from": current,
                            "to": restored_title,
                        }
                    )
                if not dry_run:
                    chapter.title_translated = restored_title

            stats["unresolved_without_cache"] = stats["missing_cache"]

            if not dry_run:
                await session.commit()

        return stats

    async def queue_reruns(
        self,
        novel_id: int,
        *,
        run_id: int | None = None,
        provider_profile: str | None = None,
        issue_ids: set[int] | None = None,
        chapter_numbers: set[int] | None = None,
    ) -> dict[str, Any]:
        run_id = await self._resolve_run_id(novel_id, run_id)
        provider = provider_profile or self.config.postprocess.local_provider_profile

        async with self.session_factory() as session:
            issue_stmt = select(ChapterQualityIssue).where(
                ChapterQualityIssue.novel_id == novel_id,
                ChapterQualityIssue.status == IssueStatus.OPEN,
                ChapterQualityIssue.action_type == "local_rerun",
            )
            if issue_ids:
                issue_stmt = issue_stmt.where(ChapterQualityIssue.id.in_(issue_ids))
            if chapter_numbers:
                issue_stmt = issue_stmt.where(ChapterQualityIssue.chapter_number.in_(chapter_numbers))

            issues_result = await session.execute(issue_stmt)
            issues = list(issues_result.scalars().all())

            # Pick one issue per chapter (highest severity first)
            issues.sort(
                key=lambda item: (
                    -_SEVERITY_RANK.get(item.severity, 0),
                    item.id,
                )
            )
            selected_by_chapter: dict[int, ChapterQualityIssue] = {}
            for issue in issues:
                selected_by_chapter.setdefault(issue.chapter_id, issue)

            selected_chapter_ids = set(selected_by_chapter.keys())
            if selected_chapter_ids:
                existing_attempt_result = await session.execute(
                    select(ChapterRepairAttempt.chapter_id)
                    .where(
                        ChapterRepairAttempt.run_id == run_id,
                        ChapterRepairAttempt.chapter_id.in_(selected_chapter_ids),
                        ChapterRepairAttempt.status.in_(
                            [RepairAttemptStatus.QUEUED, RepairAttemptStatus.RUNNING]
                        ),
                    )
                )
                active_chapter_ids = {int(row[0]) for row in existing_attempt_result.all()}
            else:
                active_chapter_ids = set()

            queued = 0
            for chapter_id, issue in selected_by_chapter.items():
                if chapter_id in active_chapter_ids:
                    continue
                attempt = ChapterRepairAttempt(
                    run_id=run_id,
                    issue_id=issue.id,
                    chapter_id=chapter_id,
                    provider_profile=provider,
                    strategy="full_rerun",
                    status=RepairAttemptStatus.QUEUED,
                )
                session.add(attempt)
                queued += 1

            await session.commit()

        await bus.emit(POSTPROCESS_PROGRESS, novel_id=novel_id, run_id=run_id, stage="queue_reruns")

        return {
            "novel_id": novel_id,
            "run_id": run_id,
            "provider_profile": provider,
            "queued": queued,
        }

    async def _build_worker(self, worker_id: int, provider_profile: str) -> TranslationWorker:
        llm = await self._create_llm(provider_profile)
        rate_limiter = self._create_rate_limiter(provider_profile)
        scanner = GlossaryScanner(
            max_recursion=self.config.glossary.max_recursion_depth,
            sticky_chapters=self.config.glossary.sticky_chapters,
        )
        examples = [
            (ex.source, ex.target, ex.annotation) if ex.annotation else (ex.source, ex.target)
            for ex in self.config.translation.examples
        ]
        return TranslationWorker(
            worker_id=worker_id,
            llm=llm,
            rate_limiter=rate_limiter,
            session_factory=self.session_factory,
            glossary_scanner=scanner,
            glossary_token_budget=self.config.translation.glossary_token_budget,
            max_source_tokens=self.config.postprocess.local_max_source_tokens,
            retry_max=self.config.pipeline.retry_max,
            retry_delay=self.config.pipeline.retry_delay_seconds,
            examples=examples,
            refine_enabled=self.config.translation.refine_enabled,
            refine_temperature=self.config.translation.refine_temperature,
            defer_api_cleanup=False,
            defer_glossary_version_bump=False,
            cleanup_timeout=self.config.translation.cleanup_timeout_seconds,
            chunk_overlap_paragraphs=self.config.translation.chunk_overlap_paragraphs,
            max_context_tokens=self.config.postprocess.local_context_tokens,
        )

    async def _snapshot_history(self, session: AsyncSession, chapter: Chapter) -> None:
        max_version_result = await session.execute(
            select(func.max(TranslationHistory.version)).where(
                TranslationHistory.chapter_id == chapter.id
            )
        )
        next_version = int(max_version_result.scalar() or 0) + 1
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

    async def _run_one_attempt(self, attempt_id: int) -> tuple[int | None, str]:
        async with self.session_factory() as session:
            attempt = await session.get(ChapterRepairAttempt, attempt_id)
            if attempt is None:
                return None, "missing"

            if attempt.status not in {RepairAttemptStatus.QUEUED, RepairAttemptStatus.FAILED}:
                return None, attempt.status.value

            attempt.status = RepairAttemptStatus.RUNNING
            await session.commit()

            chapter = await session.get(Chapter, attempt.chapter_id)
            if chapter is None:
                attempt.status = RepairAttemptStatus.SKIPPED
                attempt.error_message = "chapter not found"
                await session.commit()
                return None, attempt.status.value

            raw = (chapter.raw_content or "").strip()
            title = (chapter.title_original or "").strip()
            if not raw or (len(raw) < 120 and raw == title):
                attempt.status = RepairAttemptStatus.SKIPPED
                attempt.error_message = "source too small/title-only; requires manual source repair"
                await session.commit()
                return None, attempt.status.value

            await self._snapshot_history(session, chapter)
            novel_id = int(chapter.novel_id)
            chapter_number = int(chapter.chapter_number)

            prev_summary_result = await session.execute(
                select(Chapter.summary)
                .where(
                    Chapter.novel_id == novel_id,
                    Chapter.status == ChapterStatus.TRANSLATED,
                    Chapter.chapter_number < chapter_number,
                    Chapter.summary != "",
                )
                .order_by(Chapter.chapter_number.desc())
                .limit(1)
            )
            previous_summary = prev_summary_result.scalar_one_or_none() or ""

            novel = await session.get(Novel, novel_id)
            arc_summary = (novel.arc_summary or "") if novel else ""
            provider_profile = attempt.provider_profile or self.config.postprocess.local_provider_profile

            await session.commit()

        await bus.emit(
            POSTPROCESS_RERUN_STARTED,
            novel_id=novel_id,
            run_id=attempt.run_id,
            attempt_id=attempt_id,
        )

        try:
            worker = await self._build_worker(attempt_id, provider_profile)
            await worker.process_chapter(
                chapter_id=attempt.chapter_id,
                novel_id=novel_id,
                previous_summary=previous_summary,
                arc_summary=arc_summary,
            )
        except Exception as exc:
            async with self.session_factory() as session:
                attempt = await session.get(ChapterRepairAttempt, attempt_id)
                if attempt:
                    attempt.status = RepairAttemptStatus.FAILED
                    attempt.error_message = str(exc)
                    await session.commit()
            return None, RepairAttemptStatus.FAILED.value

        async with self.session_factory() as session:
            attempt = await session.get(ChapterRepairAttempt, attempt_id)
            chapter = await session.get(Chapter, attempt.chapter_id if attempt else 0)
            if attempt is None or chapter is None:
                return None, "missing"
            attempt.status = RepairAttemptStatus.SUCCEEDED
            attempt.tokens_in = int(chapter.token_count_source or 0)
            attempt.tokens_out = int(chapter.token_count_target or 0)
            attempt.duration_ms = int(chapter.translation_duration_ms or 0)
            attempt.error_message = ""
            await session.commit()

            return chapter.id, RepairAttemptStatus.SUCCEEDED.value

    async def run_reruns(
        self,
        novel_id: int,
        *,
        run_id: int | None = None,
        jobs: int | None = None,
        chapter_numbers: set[int] | None = None,
    ) -> dict[str, Any]:
        run_id = await self._resolve_run_id(novel_id, run_id)
        job_count = jobs if jobs is not None else self.config.postprocess.rerun_jobs
        job_count = max(1, int(job_count))

        async with self.session_factory() as session:
            attempt_stmt = (
                select(ChapterRepairAttempt)
                .join(Chapter, Chapter.id == ChapterRepairAttempt.chapter_id)
                .where(
                    ChapterRepairAttempt.run_id == run_id,
                    ChapterRepairAttempt.status == RepairAttemptStatus.QUEUED,
                    Chapter.novel_id == novel_id,
                )
                .order_by(ChapterRepairAttempt.id.asc())
            )
            if chapter_numbers:
                attempt_stmt = attempt_stmt.where(Chapter.chapter_number.in_(chapter_numbers))

            attempt_result = await session.execute(attempt_stmt)
            attempts = list(attempt_result.scalars().all())

        if not attempts:
            return {
                "novel_id": novel_id,
                "run_id": run_id,
                "jobs": job_count,
                "queued": 0,
                "succeeded": 0,
                "failed": 0,
                "skipped": 0,
                "verified": 0,
            }

        await bus.emit(POSTPROCESS_PROGRESS, novel_id=novel_id, run_id=run_id, stage="run_reruns")

        semaphore = asyncio.Semaphore(job_count)
        touched_chapters: set[int] = set()
        status_counter: Counter[str] = Counter()

        async def _runner(attempt_id: int) -> None:
            async with semaphore:
                chapter_id, status = await self._run_one_attempt(attempt_id)
                status_counter[status] += 1
                if chapter_id is not None:
                    touched_chapters.add(chapter_id)
                await bus.emit(
                    POSTPROCESS_RERUN_RESULT,
                    novel_id=novel_id,
                    run_id=run_id,
                    attempt_id=attempt_id,
                    status=status,
                )

        await asyncio.gather(*[_runner(attempt.id) for attempt in attempts])

        verified = 0
        if touched_chapters:
            scan_result = await self._scan_scope(
                novel_id,
                run_id=run_id,
                chapter_ids=touched_chapters,
                include_duplicates=False,
                min_length_ratio=0.35,
                max_length_ratio=6.0,
                min_raw_length_for_ratio=120,
                cjk_sample_limit=3,
                duplicate_min_chars=240,
                jobs=self.config.postprocess.scan_jobs,
                chunk_size=self.config.postprocess.scan_chunk_size,
            )
            verified = int(scan_result.get("scanned", 0))

        return {
            "novel_id": novel_id,
            "run_id": run_id,
            "jobs": job_count,
            "queued": len(attempts),
            "succeeded": status_counter.get(RepairAttemptStatus.SUCCEEDED.value, 0),
            "failed": status_counter.get(RepairAttemptStatus.FAILED.value, 0),
            "skipped": status_counter.get(RepairAttemptStatus.SKIPPED.value, 0),
            "verified": verified,
        }

    async def gate_novel(
        self,
        novel_id: int,
        *,
        run_id: int | None = None,
        strict: bool | None = None,
    ) -> dict[str, Any]:
        run_id = await self._resolve_run_id(novel_id, run_id)
        strict_mode = self.config.postprocess.strict_gate if strict is None else strict

        async with self.session_factory() as session:
            open_count, blocking_count = await self._count_open_and_blocking(session, novel_id)

            by_type_result = await session.execute(
                select(ChapterQualityIssue.issue_type, func.count())
                .where(
                    ChapterQualityIssue.novel_id == novel_id,
                    ChapterQualityIssue.status.in_([IssueStatus.OPEN, IssueStatus.BLOCKED]),
                )
                .group_by(ChapterQualityIssue.issue_type)
            )
            by_type = {str(row[0]): int(row[1]) for row in by_type_result.all()}

            ready = (blocking_count == 0) if strict_mode else True

            novel = await session.get(Novel, novel_id)
            if novel:
                novel.postprocess_ready = ready
                novel.postprocess_last_run_id = run_id
                novel.postprocess_updated_at = _utcnow()

            run = await session.get(PostprocessRun, run_id)
            if run:
                run.ready_passed = ready
                metrics = dict(run.metrics_json or {})
                metrics.update(
                    {
                        "gate_open_count": open_count,
                        "gate_blocking_count": blocking_count,
                        "gate_issue_counts": by_type,
                        "strict_mode": strict_mode,
                    }
                )
                run.metrics_json = metrics

            await session.commit()

        await bus.emit(
            POSTPROCESS_COMPLETE,
            novel_id=novel_id,
            run_id=run_id,
            ready_passed=ready,
        )

        return {
            "novel_id": novel_id,
            "run_id": run_id,
            "strict": strict_mode,
            "ready": ready,
            "open_count": open_count,
            "blocking_count": blocking_count,
            "issue_counts": by_type,
        }

    async def prepare_novel(
        self,
        novel_id: int,
        *,
        provider_profile: str | None = None,
        jobs: int | None = None,
        export_format: str = "markdown",
        output_dir: str | None = None,
        title_mode: str = "source",
        glossary_enforce: bool = False,
        created_by: str = "cli",
    ) -> dict[str, Any]:
        provider = provider_profile or self.config.postprocess.local_provider_profile
        run_cfg = {
            "mode": "prepare",
            "provider_profile": provider,
            "jobs": jobs,
            "export_format": export_format,
            "title_mode": title_mode,
            "glossary_enforce": glossary_enforce,
        }
        run_id = await self._create_run(
            novel_id,
            mode="prepare",
            created_by=created_by,
            config_json=run_cfg,
        )

        try:
            await bus.emit(POSTPROCESS_PROGRESS, novel_id=novel_id, run_id=run_id, stage="prepare_scan")
            scan_result = await self._scan_scope(
                novel_id,
                run_id=run_id,
                chapter_ids=None,
                include_duplicates=True,
                min_length_ratio=0.35,
                max_length_ratio=6.0,
                min_raw_length_for_ratio=120,
                cjk_sample_limit=3,
                duplicate_min_chars=240,
                jobs=self.config.postprocess.scan_jobs,
                chunk_size=self.config.postprocess.scan_chunk_size,
            )

            fix_result = await self.apply_code_fixes(
                novel_id,
                run_id=run_id,
                title_mode=title_mode,
                glossary_enforce=glossary_enforce,
                dry_run=False,
                apply_json_unwrap=True,
            )

            queue_result = await self.queue_reruns(
                novel_id,
                run_id=run_id,
                provider_profile=provider,
            )

            rerun_result = await self.run_reruns(
                novel_id,
                run_id=run_id,
                jobs=jobs,
            )

            await bus.emit(POSTPROCESS_PROGRESS, novel_id=novel_id, run_id=run_id, stage="prepare_verify")
            verify_result = await self._scan_scope(
                novel_id,
                run_id=run_id,
                chapter_ids=None,
                include_duplicates=True,
                min_length_ratio=0.35,
                max_length_ratio=6.0,
                min_raw_length_for_ratio=120,
                cjk_sample_limit=3,
                duplicate_min_chars=240,
                jobs=self.config.postprocess.scan_jobs,
                chunk_size=self.config.postprocess.scan_chunk_size,
            )

            gate_result = await self.gate_novel(
                novel_id,
                run_id=run_id,
                strict=self.config.postprocess.strict_gate,
            )

            exported_paths: list[str] = []
            if gate_result["ready"]:
                out_dir = output_dir or self.config.output.directory
                if export_format in {"markdown", "both"}:
                    from src.modules.ingest.export import export_novel

                    md_path = await export_novel(
                        novel_id=novel_id,
                        session_factory=self.session_factory,
                        output_dir=out_dir,
                        include_front_matter=self.config.output.include_front_matter,
                        include_notes=self.config.output.include_translation_notes,
                    )
                    exported_paths.append(str(md_path))
                if export_format in {"epub", "both"}:
                    from src.modules.ingest.epub_export import export_novel_epub

                    epub_path = await export_novel_epub(
                        novel_id=novel_id,
                        session_factory=self.session_factory,
                        output_dir=out_dir,
                    )
                    exported_paths.append(str(epub_path))

            manifest = {
                "novel_id": novel_id,
                "run_id": run_id,
                "scan": scan_result,
                "fix": fix_result,
                "queue": queue_result,
                "rerun": rerun_result,
                "verify": verify_result,
                "gate": gate_result,
                "exported_paths": exported_paths,
            }

            manifest_dir = Path(output_dir or self.config.output.directory)
            manifest_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = manifest_dir / f"prep_manifest_novel{novel_id}_run{run_id}.json"
            manifest_path.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            await self._set_run_status(
                run_id,
                PostprocessRunStatus.COMPLETE,
                metrics_json=manifest,
                ready_passed=bool(gate_result["ready"]),
            )

            await bus.emit(
                POSTPROCESS_COMPLETE,
                novel_id=novel_id,
                run_id=run_id,
                ready_passed=bool(gate_result["ready"]),
            )

            return {
                "run_id": run_id,
                "ready": bool(gate_result["ready"]),
                "manifest_path": str(manifest_path),
                "exported_paths": exported_paths,
            }
        except Exception as exc:
            await self._set_run_status(run_id, PostprocessRunStatus.FAILED)
            await bus.emit(
                POSTPROCESS_ERROR,
                novel_id=novel_id,
                run_id=run_id,
                error=str(exc),
            )
            raise

    # --- LLM CJK cleanup ---

    @staticmethod
    def _estimate_fragment_tokens(fragment: CJKFragment) -> int:
        from src.modules.glossary.scanner import estimate_tokens

        payload = (
            f"{fragment.context_before}\n"
            f"{fragment.fragment}\n"
            f"{fragment.context_after}\n"
            f"{fragment.field}\n"
        )
        return max(48, estimate_tokens(payload) + 20)

    @classmethod
    def _chunk_fragment_work_items(
        cls,
        fragments: list[CJKFragment],
        target_prompt_tokens: int = 8000,
    ) -> list[list[CJKFragment]]:
        """Split fragments into token-budgeted batches for batch cleanup calls.

        Default 8k tokens per batch — fits comfortably in 128k context windows
        and keeps thinking + JSON output within ~12k output tokens.
        """
        if not fragments:
            return []

        target = max(400, int(target_prompt_tokens))
        batches: list[list[CJKFragment]] = []
        current: list[CJKFragment] = []
        current_tokens = 0

        for frag in fragments:
            est = cls._estimate_fragment_tokens(frag)
            if current and current_tokens + est > target:
                batches.append(current)
                current = []
                current_tokens = 0
            current.append(frag)
            current_tokens += est

        if current:
            batches.append(current)
        return batches

    # Regex for detecting hyphenated-word context around a fragment
    _DASH_BEFORE_RE = re.compile(r"[a-zA-Z]-$")
    _DASH_AFTER_RE = re.compile(r"^-[a-zA-Z]")

    @staticmethod
    def _validate_cleanup_proposal(
        frag: CJKFragment, proposed_english: str,
    ) -> str | None:
        """Check a proposed replacement for suspicious patterns.

        Returns a warning string if the proposal is suspect, else None.
        """
        warnings: list[str] = []

        # Check if replacement contains a hyphen that could break a compound word
        if "-" in proposed_english:
            warnings.append("Replacement contains hyphen — may break compound word")

        # Check if fragment sits inside a hyphenated English word
        ctx_before = frag.context_before or ""
        ctx_after = frag.context_after or ""
        if PostprocessEngine._DASH_BEFORE_RE.search(ctx_before):
            warnings.append("Fragment follows a hyphenated word (…X-<CJK>)")
        if PostprocessEngine._DASH_AFTER_RE.match(ctx_after):
            warnings.append("Fragment precedes a hyphenated word (<CJK>-X…)")

        return "; ".join(warnings) if warnings else None

    @staticmethod
    def _apply_fragment_replacements(
        body_text: str,
        summary_text: str,
        fragments: list[CJKFragment],
        replacements: dict[int, str],
    ) -> tuple[str, str, int]:
        """Apply LLM-produced replacements to body and summary texts.

        Replacements are applied in reverse position order to preserve offsets.
        """
        from src.engine.pipeline import TranslationPipeline

        body = body_text
        summary = summary_text

        body_repls: list[tuple[CJKFragment, str]] = []
        summary_repls: list[tuple[CJKFragment, str]] = []
        for frag_id, fragment in enumerate(fragments, start=1):
            english = replacements.get(frag_id, "").strip()
            if not english:
                continue
            if fragment.field == "summary":
                summary_repls.append((fragment, english))
            else:
                body_repls.append((fragment, english))

        for fragment, replacement in sorted(body_repls, key=lambda x: x[0].position, reverse=True):
            body = TranslationPipeline._replace_fragment_at_position(
                body, fragment.fragment, fragment.position, replacement,
            )
        for fragment, replacement in sorted(summary_repls, key=lambda x: x[0].position, reverse=True):
            summary = TranslationPipeline._replace_fragment_at_position(
                summary, fragment.fragment, fragment.position, replacement,
            )
        return body, summary, len(body_repls) + len(summary_repls)

    async def _create_cleanup_llm(self, provider_profile: str) -> OpenAICompatibleLLM:
        """Build an LLM instance tuned for fragment cleanup."""
        provider = self.config.api.get(provider_profile)
        if provider is None:
            raise ValueError(f"Unknown provider profile: {provider_profile}")

        model_name = (provider.model or "").strip()
        if not model_name or model_name.lower() in {"auto", "local-model", "default"}:
            model_name = await self._discover_provider_model(provider.base_url, provider.api_key)

        return OpenAICompatibleLLM(
            base_url=provider.base_url,
            api_key=provider.api_key,
            model=model_name,
            temperature=provider.temperature if provider.temperature is not None else 0.7,
            max_tokens=provider.max_output_tokens or 40000,
            frequency_penalty=0.0,
            no_json_mode=provider.no_json_mode,
            extra_body=dict(provider.extra_body) if provider.extra_body else {},
        )

    @staticmethod
    def _parse_cleanup_replacements(raw_response: str) -> dict[int, str]:
        """Parse {"replacements": [{"id": N, "sentence": "..."}]} from raw LLM output.

        Also accepts "english" key for backward compat with fragment-level cleanup.
        Uses the same defensive parsing as _parse_json_response: handles
        markdown fences, <think> tags, and trailing garbage.
        """
        from src.modules.llm.openai_compat import _parse_json_response

        parsed = _parse_json_response(raw_response)
        if parsed is None:
            return {}

        repls = parsed.get("replacements")
        if not isinstance(repls, list):
            return {}

        out: dict[int, str] = {}
        for item in repls:
            if not isinstance(item, dict):
                continue
            try:
                frag_id = int(item["id"])
                # Accept both "sentence" (new) and "english" (legacy) keys
                text = str(
                    item.get("sentence") or item.get("english", "")
                ).strip()
                if text and frag_id >= 1:
                    out[frag_id] = text
            except (KeyError, ValueError, TypeError):
                continue
        return out

    async def propose_llm_cleanup(
        self,
        novel_id: int,
        *,
        run_id: int | None = None,
        provider_profile: str | None = None,
        chapter_numbers: set[int] | None = None,
        jobs: int = 4,
    ) -> CleanupProposalSet | None:
        """Propose LLM cleanup replacements without applying them.

        Sends full chapter English text + sentences containing CJK per chapter.
        The model returns cleaned sentences (whole-sentence replacement avoids
        spacing/overlap issues from fragment-level splicing).

        Returns a CleanupProposalSet with sentence-level proposals,
        or None if no CJK sentences were found.
        """
        from src.engine.workers import (
            CJKSentence,
            extract_cjk_fragments_sentence_window,
            extract_cjk_sentences,
        )
        from src.modules.glossary.prompt_builder import build_chapter_context_cleanup_prompt

        run_id = await self._resolve_run_id(novel_id, run_id)
        provider = provider_profile or self.config.postprocess.cleanup_provider
        await bus.emit(
            POSTPROCESS_PROGRESS,
            novel_id=novel_id, run_id=run_id, stage="llm_cleanup",
        )

        # 1. Load open stray_cjk issues (medium and lower only —
        #    high-severity chapters deserve full reruns, not cleanup).
        async with self.session_factory() as session:
            issue_stmt = select(ChapterQualityIssue).where(
                ChapterQualityIssue.novel_id == novel_id,
                ChapterQualityIssue.status.in_([IssueStatus.OPEN, IssueStatus.BLOCKED]),
                ChapterQualityIssue.issue_type == "stray_cjk",
                ChapterQualityIssue.severity != "high",
            )
            if chapter_numbers:
                issue_stmt = issue_stmt.where(
                    ChapterQualityIssue.chapter_number.in_(chapter_numbers),
                )
            issues_result = await session.execute(issue_stmt)
            issues = list(issues_result.scalars().all())

        if not issues:
            return None

        chapter_ids = {issue.chapter_id for issue in issues}
        issue_by_chapter: dict[int, int] = {
            issue.chapter_id: issue.id for issue in issues
        }

        # 2. Load affected chapters ---
        async with self.session_factory() as session:
            ch_result = await session.execute(
                select(Chapter).where(Chapter.id.in_(chapter_ids))
            )
            chapters_orm = {ch.id: ch for ch in ch_result.scalars().all()}

        # Snapshot chapter text for later apply
        chapters_snapshot: dict[int, dict] = {
            ch_id: {
                "translated_content": ch.translated_content or "",
                "summary": ch.summary or "",
            }
            for ch_id, ch in chapters_orm.items()
        }

        # 3. Extract CJK sentences per chapter ---
        chapter_sent_slices: dict[int, tuple[int, int]] = {}
        all_sents: list[CJKSentence] = []

        # Also extract fragments for counting (used by issue resolution)
        chapter_frag_slices: dict[int, tuple[int, int]] = {}
        all_frags: list[CJKFragment] = []

        for chapter_id in sorted(chapters_orm):
            chapter = chapters_orm[chapter_id]
            body = chapter.translated_content or ""
            summary = chapter.summary or ""

            # Sentences for the LLM prompt
            sent_start = len(all_sents)
            all_sents.extend(extract_cjk_sentences(
                chapter_id=chapter.id,
                chapter_number=chapter.chapter_number,
                text=body, field_name="body",
            ))
            all_sents.extend(extract_cjk_sentences(
                chapter_id=chapter.id,
                chapter_number=chapter.chapter_number,
                text=summary, field_name="summary",
            ))
            sent_end = len(all_sents)
            if sent_end > sent_start:
                chapter_sent_slices[chapter_id] = (sent_start, sent_end)

            # Fragments for counting/tracking
            frag_start = len(all_frags)
            all_frags.extend(extract_cjk_fragments_sentence_window(
                chapter_id=chapter.id,
                chapter_number=chapter.chapter_number,
                text=body, field_name="body",
            ))
            all_frags.extend(extract_cjk_fragments_sentence_window(
                chapter_id=chapter.id,
                chapter_number=chapter.chapter_number,
                text=summary, field_name="summary",
            ))
            frag_end = len(all_frags)
            if frag_end > frag_start:
                chapter_frag_slices[chapter_id] = (frag_start, frag_end)

        if not all_sents:
            return None

        # 4. Create cleanup LLM ---
        llm = await self._create_cleanup_llm(provider)
        provider_cfg = self.config.api.get(provider)
        request_delay = provider_cfg.request_delay if provider_cfg and provider_cfg.request_delay else 2.0

        # 5. Fire one request per chapter sequentially with fixed delay.
        # Failed chapters go to a retry queue for one more attempt at the end.
        sentence_replacements: dict[int, str] = {}  # global_sent_idx(1-based) -> cleaned sentence
        chapters_succeeded = 0
        chapters_failed = 0
        total_chapters = len(chapter_sent_slices)
        retry_queue: list[tuple[int, int, int]] = []  # (chapter_id, sent_start, sent_end)

        async def _run_chapter(chapter_id: int, sent_start: int, sent_end: int) -> bool:
            chapter = chapters_orm[chapter_id]
            ch_sents = all_sents[sent_start:sent_end]
            chapter_text = (chapter.translated_content or "") + "\n\n" + (chapter.summary or "")

            prompt = build_chapter_context_cleanup_prompt(
                chapter_text=chapter_text.strip(),
                chapter_number=chapter.chapter_number,
                sentences=ch_sents,
            )
            try:
                result = await llm.translate(prompt.messages, json_retry=0)
            except Exception:
                logger.exception(
                    "LLM cleanup failed for chapter %d (id=%d)",
                    chapter.chapter_number, chapter_id,
                )
                return False

            repls = self._parse_cleanup_replacements(result.raw_response)
            if not repls:
                logger.warning(
                    "Chapter %d: no replacements parsed from response (len=%d)",
                    chapter.chapter_number, len(result.raw_response),
                )
                return False

            first_global = sent_start + 1  # 1-based
            for local_id, cleaned in repls.items():
                if 1 <= local_id <= len(ch_sents):
                    sentence_replacements[first_global + local_id - 1] = cleaned
            return True

        # Stagger-launch all chapters concurrently, 1 request every request_delay seconds.
        async def _staggered_dispatch(
            items: list[tuple[int, int, int]],
        ) -> list[tuple[int, int, int, bool]]:
            """Fire requests with staggered starts, return (ch_id, s, e, ok)."""
            results: list[tuple[int, int, int, bool]] = []
            tasks: list[asyncio.Task] = []

            async def _wrapped(ch_id: int, s: int, e: int, idx: int):
                ok = await _run_chapter(ch_id, s, e)
                await bus.emit(
                    POSTPROCESS_PROGRESS,
                    novel_id=novel_id, run_id=run_id,
                    stage=f"llm_cleanup {idx + 1}/{total_chapters}",
                )
                return (ch_id, s, e, ok)

            for i, (ch_id, s_start, s_end) in enumerate(items):
                task = asyncio.create_task(_wrapped(ch_id, s_start, s_end, i))
                tasks.append(task)
                await asyncio.sleep(request_delay)

            for t in tasks:
                results.append(await t)
            return results

        chapter_items = [(ch_id, s, e) for ch_id, (s, e) in chapter_sent_slices.items()]
        dispatch_results = await _staggered_dispatch(chapter_items)

        for ch_id, s_start, s_end, ok in dispatch_results:
            if ok:
                chapters_succeeded += 1
            else:
                retry_queue.append((ch_id, s_start, s_end))

        # Retry failed chapters once (also staggered)
        if retry_queue:
            for ch_id, _, _ in retry_queue:
                logger.info("Retrying chapter %d", chapters_orm[ch_id].chapter_number)
            retry_results = await _staggered_dispatch(retry_queue)
            for _, _, _, ok in retry_results:
                if ok:
                    chapters_succeeded += 1
                else:
                    chapters_failed += 1

        # Convert sentence replacements into CleanupProposal objects,
        # rejecting cleaned sentences that still contain CJK or diverged too much.
        _cjk_check = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]")
        proposals: list[CleanupProposal] = []
        skipped = 0
        for global_idx_1based, cleaned in sorted(sentence_replacements.items()):
            sent = all_sents[global_idx_1based - 1]
            # Reject if cleaned sentence still has CJK
            if _cjk_check.search(cleaned):
                logger.warning(
                    "Rejecting cleaned sentence (still has CJK): ch%d %r",
                    sent.chapter_number, cleaned[:80],
                )
                skipped += 1
                continue
            # Reject if non-CJK (English) portion grew drastically — sign of hallucination.
            # CJK→English naturally expands, so only measure English-part growth.
            orig_non_cjk = _cjk_check.sub("", sent.sentence)
            orig_eng_len = len(orig_non_cjk.strip())
            if orig_eng_len > 20 and len(cleaned) > orig_eng_len * 3:
                logger.warning(
                    "Rejecting cleaned sentence (English portion 3x+ divergence): ch%d eng=%d new=%d",
                    sent.chapter_number, orig_eng_len, len(cleaned),
                )
                skipped += 1
                continue
            proposals.append(CleanupProposal(
                global_index=global_idx_1based,
                chapter_id=sent.chapter_id,
                chapter_number=sent.chapter_number,
                fragment=sent.sentence,  # original sentence (with CJK)
                context_before="",
                context_after="",
                field=sent.field,
                position=sent.position,
                proposed_english=cleaned,  # cleaned sentence (no CJK)
                warning=None,
            ))
        if skipped:
            logger.info("Skipped %d sentence replacement(s) that failed sanity checks", skipped)

        return CleanupProposalSet(
            novel_id=novel_id,
            run_id=run_id,
            proposals=proposals,
            all_frags=all_frags,
            chapter_frag_slices=chapter_frag_slices,
            issue_by_chapter=issue_by_chapter,
            chapters=chapters_snapshot,
            all_sents=all_sents,
            chapter_sent_slices=chapter_sent_slices,
        )

    async def apply_llm_cleanup(
        self,
        proposal_set: CleanupProposalSet,
        accepted: list[CleanupProposal],
    ) -> dict[str, Any]:
        """Apply accepted sentence-level cleanup proposals to the database.

        Each proposal maps an original sentence (with CJK) to its cleaned version.
        Replaces sentences positionally in reverse order to preserve offsets.
        """
        novel_id = proposal_set.novel_id
        run_id = proposal_set.run_id

        empty_result: dict[str, Any] = {
            "novel_id": novel_id, "run_id": run_id,
            "chapters_processed": 0, "fragments_total": len(proposal_set.all_frags),
            "batches_total": 0, "replacements_applied": 0,
            "issues_resolved": 0,
        }

        if not accepted:
            return empty_result

        # Group accepted proposals by chapter_id
        from collections import defaultdict
        by_chapter: dict[int, list[CleanupProposal]] = defaultdict(list)
        for p in accepted:
            by_chapter[p.chapter_id].append(p)

        total_applied = 0
        issues_resolved = 0
        chapters_touched: set[int] = set()

        for chapter_id, ch_proposals in by_chapter.items():
            # Sort by position descending so we can replace without offset drift
            ch_proposals.sort(key=lambda p: p.position, reverse=True)

            async with self.session_factory() as session:
                ch = await session.get(Chapter, chapter_id)
                if not ch:
                    continue

                # Snapshot pre-cleanup text into TranslationHistory for undo
                await self._snapshot_history(session, ch)

                body = ch.translated_content or ""
                summary = ch.summary or ""

                for p in ch_proposals:
                    old_sent = p.fragment  # original sentence with CJK
                    # Preserve trailing whitespace from original sentence
                    # that the LLM replacement might have stripped.
                    repl = p.proposed_english
                    stripped_old = old_sent.rstrip()
                    trail = old_sent[len(stripped_old):]
                    if trail and not repl.endswith(trail):
                        repl = repl.rstrip() + trail

                    if p.field == "summary":
                        pos = p.position
                        end = pos + len(old_sent)
                        if summary[pos:end] == old_sent:
                            summary = summary[:pos] + repl + summary[end:]
                        else:
                            idx = summary.find(old_sent)
                            if idx >= 0:
                                summary = summary[:idx] + repl + summary[idx + len(old_sent):]
                    else:
                        pos = p.position
                        end = pos + len(old_sent)
                        if body[pos:end] == old_sent:
                            body = body[:pos] + repl + body[end:]
                        else:
                            idx = body.find(old_sent)
                            if idx >= 0:
                                body = body[:idx] + repl + body[idx + len(old_sent):]

                    total_applied += 1

                ch.translated_content = body
                ch.summary = summary
                chapters_touched.add(chapter_id)

                remaining = TranslationWorker._count_cjk_chars(
                    f"{body}\n{summary}"
                )
                issue_id = proposal_set.issue_by_chapter.get(chapter_id)
                if remaining == 0 and issue_id:
                    issue_obj = await session.get(ChapterQualityIssue, issue_id)
                    if issue_obj:
                        issue_obj.status = IssueStatus.RESOLVED
                        issue_obj.updated_at = _utcnow()
                        issues_resolved += 1

                await session.commit()

        # Emit final update
        async with self.session_factory() as session:
            open_count, blocking_count = await self._count_open_and_blocking(session, novel_id)
        await bus.emit(
            POSTPROCESS_ISSUES_UPDATED,
            novel_id=novel_id, run_id=run_id,
            open_count=open_count, blocking_count=blocking_count,
        )

        return {
            "novel_id": novel_id,
            "run_id": run_id,
            "chapters_processed": len(chapters_touched),
            "fragments_total": len(proposal_set.all_frags),
            "batches_total": 0,
            "batches_succeeded": 0,
            "batches_failed": 0,
            "replacements_applied": total_applied,
            "issues_resolved": issues_resolved,
        }

    async def run_llm_cleanup(
        self,
        novel_id: int,
        *,
        run_id: int | None = None,
        provider_profile: str | None = None,
        chapter_numbers: set[int] | None = None,
        jobs: int = 4,
    ) -> dict[str, Any]:
        """Run sentence-level LLM cleanup (propose + apply all).

        Thin wrapper around propose_llm_cleanup() and apply_llm_cleanup()
        that accepts all proposals. Used by CLI and as default behavior.
        """
        proposal_set = await self.propose_llm_cleanup(
            novel_id,
            run_id=run_id,
            provider_profile=provider_profile,
            chapter_numbers=chapter_numbers,
            jobs=jobs,
        )
        if proposal_set is None:
            run_id = await self._resolve_run_id(novel_id, run_id)
            return {
                "novel_id": novel_id, "run_id": run_id,
                "chapters_processed": 0, "fragments_total": 0,
                "batches_total": 0, "replacements_applied": 0,
                "issues_resolved": 0,
            }
        return await self.apply_llm_cleanup(proposal_set, proposal_set.proposals)

    async def run_proofread(
        self,
        novel_id: int,
        *,
        provider_profile: str | None = None,
        chapter_numbers: set[int] | None = None,
        with_source: bool = False,
        force: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Full-chapter CJK cleanup: send complete English text, replace stray Chinese.

        Targets chapters with open stray_cjk issues by default.
        Use --force to process all translated chapters regardless.
        English-only by default; --with-source includes Chinese for reference.
        """
        from src.modules.glossary.prompt_builder import build_full_proofread_prompt

        provider_name = (
            provider_profile
            or self.config.postprocess.proofread_provider
            or self.config.postprocess.cleanup_provider
        )
        provider = self.config.api.get(provider_name)
        if not provider:
            raise ValueError(f"Unknown provider: {provider_name}")

        # 1. Find chapters to proofread
        async with self.session_factory() as session:
            if chapter_numbers:
                ch_result = await session.execute(
                    select(Chapter).where(
                        Chapter.novel_id == novel_id,
                        Chapter.chapter_number.in_(chapter_numbers),
                    )
                )
                all_chapters = list(ch_result.scalars().all())
            elif force:
                ch_result = await session.execute(
                    select(Chapter).where(
                        Chapter.novel_id == novel_id,
                        Chapter.status == ChapterStatus.TRANSLATED,
                    )
                )
                all_chapters = list(ch_result.scalars().all())
            else:
                # Default: chapters with open stray_cjk issues
                issue_result = await session.execute(
                    select(ChapterQualityIssue.chapter_id).where(
                        ChapterQualityIssue.novel_id == novel_id,
                        ChapterQualityIssue.status.in_([IssueStatus.OPEN, IssueStatus.BLOCKED]),
                        ChapterQualityIssue.issue_type == "stray_cjk",
                    )
                )
                chapter_ids = {r[0] for r in issue_result.all()}
                if not chapter_ids:
                    logger.info("No stray_cjk issues found for novel %d", novel_id)
                    return {"novel_id": novel_id, "chapters_processed": 0, "chapters_cleaned": 0,
                            "chapters_failed": 0, "skipped_already_proofread": 0}
                ch_result = await session.execute(
                    select(Chapter).where(Chapter.id.in_(chapter_ids))
                )
                all_chapters = list(ch_result.scalars().all())

        # Filter out already-proofread (unless --force or explicit --chapters)
        if not force and not chapter_numbers:
            chapters = [c for c in all_chapters if c.proofread_at is None]
        else:
            chapters = list(all_chapters)

        chapters.sort(key=lambda c: c.chapter_number)
        skipped = len(all_chapters) - len(chapters)

        if not chapters:
            logger.info("No chapters to proofread for novel %d", novel_id)
            return {"novel_id": novel_id, "chapters_processed": 0, "chapters_cleaned": 0,
                    "chapters_failed": 0, "skipped_already_proofread": skipped}

        logger.info(
            "Proofread: %d chapters for novel %d (provider=%s, with_source=%s, skipped=%d)",
            len(chapters), novel_id, provider_name, with_source, skipped,
        )

        if dry_run:
            for ch in chapters:
                logger.info("  [dry-run] ch %d: %d chars", ch.chapter_number, len(ch.translated_content or ""))
            return {"novel_id": novel_id, "chapters_processed": len(chapters), "chapters_cleaned": 0,
                    "chapters_failed": 0, "skipped_already_proofread": skipped, "dry_run": True}

        # 2. Build prompts
        chapter_prompts: list[tuple[Chapter, list[dict]]] = []
        for ch in chapters:
            prompt = build_full_proofread_prompt(
                translated_body=ch.translated_content or "",
                chapter_number=ch.chapter_number,
                title_translated=ch.title_translated or "",
                source_text=(ch.raw_content or "") if with_source else "",
                with_source=with_source,
            )
            chapter_prompts.append((ch, prompt.messages))

        # 3. Create LLM — always raw text output (no JSON wrapping for full chapters)
        llm = OpenAICompatibleLLM(
            base_url=provider.base_url,
            api_key=provider.api_key,
            model=provider.model,
            temperature=self.config.postprocess.proofread_temperature,
            max_tokens=provider.max_output_tokens,
            frequency_penalty=0.0,
            timeout=provider.timeout,
            no_json_mode=True,
            extra_body=provider.extra_body,
        )

        # 4. Queue-based RPM dispatch
        rpm_limit = self.config.postprocess.proofread_rpm or provider.max_rpm or 30
        interval = 60.0 / rpm_limit
        max_retries = self.config.pipeline.retry_max
        cleaned_count = 0
        failed_count = 0

        logger.info(
            "Proofread dispatch: %d chapters, rpm %d, interval %.2fs",
            len(chapter_prompts), rpm_limit, interval,
        )

        dispatch_queue: asyncio.Queue[tuple[Chapter, list[dict], int]] = asyncio.Queue()
        for ch, msgs in chapter_prompts:
            dispatch_queue.put_nowait((ch, msgs, 0))

        async def _proofread_one(chapter: Chapter, messages: list[dict], attempt: int):
            nonlocal cleaned_count, failed_count

            result = None
            try:
                result = await llm.translate(messages)
            except Exception as e:
                if attempt < max_retries:
                    logger.warning(
                        "Proofread ch %d: error (attempt %d/%d): %s — re-queued",
                        chapter.chapter_number, attempt + 1, max_retries + 1, e,
                    )
                    await dispatch_queue.put((chapter, messages, attempt + 1))
                    return
                else:
                    logger.error("Proofread ch %d: all retries exhausted: %s", chapter.chapter_number, e)
                    failed_count += 1
                    return

            if not result or not result.body:
                logger.warning("Proofread ch %d: empty response", chapter.chapter_number)
                failed_count += 1
                return

            # Strip prompt artifacts the model may have echoed back
            cleaned_body = _strip_proofread_artifacts(result.body)

            # Length validation — don't overwrite with truncated output
            original_len = len(chapter.translated_content or "")
            new_len = len(cleaned_body)
            if original_len > 0 and new_len < original_len * 0.5:
                logger.warning(
                    "Proofread ch %d: output too short (%d vs %d chars, %.0f%%), skipping",
                    chapter.chapter_number, new_len, original_len, new_len / original_len * 100,
                )
                failed_count += 1
                return

            # Snapshot history + persist
            async with self.session_factory() as sess:
                ch = await sess.get(Chapter, chapter.id)
                if not ch:
                    return
                await self._snapshot_history(sess, ch)
                ch.translated_content = cleaned_body
                ch.proofread_at = _utcnow()
                ch.proofread_model = result.model or provider.model
                await sess.commit()

            cleaned_count += 1
            logger.info(
                "Proofread ch %d done (%d→%d tokens)",
                chapter.chapter_number, result.tokens_input, result.tokens_output,
            )

        # Dispatch loop — retries go to back of queue
        tasks: set[asyncio.Task] = set()
        while not self._shutdown_requested():
            done = {t for t in tasks if t.done()}
            tasks -= done

            try:
                ch, msgs, attempt = dispatch_queue.get_nowait()
            except asyncio.QueueEmpty:
                if not tasks:
                    break
                await asyncio.sleep(interval)
                continue

            tasks.add(asyncio.create_task(_proofread_one(ch, msgs, attempt)))
            await asyncio.sleep(interval)

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        # 5. Resolve stray_cjk issues for cleaned chapters
        if cleaned_count > 0:
            from src.engine.workers import TranslationWorker

            resolved_count = 0
            async with self.session_factory() as sess:
                for ch_obj, _ in chapter_prompts:
                    ch = await sess.get(Chapter, ch_obj.id)
                    if not ch or not ch.proofread_at:
                        continue
                    remaining = TranslationWorker._count_cjk_chars(ch.translated_content or "")
                    if remaining == 0:
                        issue_result = await sess.execute(
                            select(ChapterQualityIssue).where(
                                ChapterQualityIssue.chapter_id == ch.id,
                                ChapterQualityIssue.issue_type == "stray_cjk",
                                ChapterQualityIssue.status.in_([IssueStatus.OPEN, IssueStatus.BLOCKED]),
                            )
                        )
                        for issue in issue_result.scalars().all():
                            issue.status = IssueStatus.RESOLVED
                            resolved_count += 1
                await sess.commit()
            if resolved_count:
                logger.info("Proofread: resolved %d stray_cjk issues", resolved_count)

        logger.info(
            "Proofread complete: %d cleaned, %d failed, %d skipped",
            cleaned_count, failed_count, skipped,
        )
        return {
            "novel_id": novel_id,
            "chapters_processed": len(chapters),
            "chapters_cleaned": cleaned_count,
            "chapters_failed": failed_count,
            "skipped_already_proofread": skipped,
        }

    def _shutdown_requested(self) -> bool:
        """Check if shutdown was requested. Override in subclass if needed."""
        return False

    async def fetch_issues(
        self,
        novel_id: int,
        *,
        run_id: int | None = None,
        status: str = "open_or_blocked",
        limit: int = 5000,
    ) -> list[dict[str, Any]]:
        async with self.session_factory() as session:
            stmt = select(ChapterQualityIssue).where(ChapterQualityIssue.novel_id == novel_id)
            if run_id is not None:
                stmt = stmt.where(ChapterQualityIssue.run_id == run_id)

            if status == "open_or_blocked":
                stmt = stmt.where(ChapterQualityIssue.status.in_([IssueStatus.OPEN, IssueStatus.BLOCKED]))
            elif status == "open":
                stmt = stmt.where(ChapterQualityIssue.status == IssueStatus.OPEN)
            elif status == "blocked":
                stmt = stmt.where(ChapterQualityIssue.status == IssueStatus.BLOCKED)
            elif status == "resolved":
                stmt = stmt.where(ChapterQualityIssue.status == IssueStatus.RESOLVED)

            stmt = stmt.order_by(ChapterQualityIssue.chapter_number.asc(), ChapterQualityIssue.id.asc()).limit(limit)
            result = await session.execute(stmt)
            issues = list(result.scalars().all())

        output: list[dict[str, Any]] = []
        for issue in issues:
            output.append(
                {
                    "id": issue.id,
                    "run_id": issue.run_id,
                    "chapter_id": issue.chapter_id,
                    "chapter_number": issue.chapter_number,
                    "issue_type": issue.issue_type,
                    "severity": issue.severity,
                    "action_type": issue.action_type,
                    "status": issue.status.value,
                    "blocking": bool(issue.blocking),
                    "details": issue.details_json or {},
                }
            )
        return output

    async def set_issue_status(self, issue_id: int, status: IssueStatus, *, note: str = "") -> bool:
        async with self.session_factory() as session:
            issue = await session.get(ChapterQualityIssue, issue_id)
            if issue is None:
                return False

            issue.status = status
            details = dict(issue.details_json or {})
            if note:
                details["manual_note"] = note
            issue.details_json = details
            issue.updated_at = _utcnow()
            await session.commit()
            return True

    async def summarize_run(self, run_id: int) -> dict[str, Any] | None:
        async with self.session_factory() as session:
            run = await session.get(PostprocessRun, run_id)
            if run is None:
                return None
            return {
                "id": run.id,
                "novel_id": run.novel_id,
                "status": run.status.value,
                "mode": run.mode,
                "ready_passed": run.ready_passed,
                "started_at": run.started_at.isoformat() if run.started_at else "",
                "finished_at": run.finished_at.isoformat() if run.finished_at else "",
                "metrics": run.metrics_json or {},
            }
