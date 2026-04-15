"""Import novels via external so-novel CLI."""

from __future__ import annotations

import asyncio
import configparser
import logging
import os
import shlex
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.exceptions import ConfigError
from src.core.models import Novel
from src.modules.ingest.local_files import import_local_novel

logger = logging.getLogger(__name__)


def is_http_url_source(source: str) -> bool:
    parsed = urlparse((source or "").strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _read_sonovel_download_dir(config_file: Path, home: Path) -> Path:
    parser = configparser.ConfigParser()
    parser.read(config_file, encoding="utf-8")
    raw = parser.get("download", "download-path", fallback="downloads").strip() or "downloads"
    path = Path(raw)
    return path if path.is_absolute() else (home / path)


def _resolve_sonovel_home(so_novel_cmd: str, so_novel_home: str | None) -> tuple[list[str], Path]:
    cmd = shlex.split((so_novel_cmd or "").strip())
    if not cmd:
        raise ConfigError("so-novel command is empty")

    if so_novel_home:
        home = Path(so_novel_home).expanduser().resolve()
        if not home.exists():
            raise ConfigError(f"so-novel home path does not exist: {home}")
        return cmd, home

    executable = shutil.which(cmd[0]) if not Path(cmd[0]).is_absolute() else cmd[0]
    candidate_homes: list[Path] = []
    if executable:
        candidate_homes.append(Path(executable).resolve().parent)
    candidate_homes.append(Path.cwd().resolve())

    for home in candidate_homes:
        if (home / "config.ini").exists() and (home / "rules").is_dir():
            return cmd, home

    hint = (
        "Could not auto-detect so-novel home. Pass --so-novel-home pointing to the directory "
        "that contains config.ini and rules/."
    )
    raise ConfigError(hint)


@dataclass(slots=True)
class SoNovelRunResult:
    output_txt: Path
    stdout: str
    stderr: str
    return_code: int


async def _run_so_novel_download(
    source_url: str,
    *,
    so_novel_cmd: str = "sonovel",
    so_novel_home: str | None = None,
    timeout_seconds: int = 7200,
) -> SoNovelRunResult:
    if not is_http_url_source(source_url):
        raise ConfigError(f"so-novel source must be an http(s) URL: {source_url}")

    cmd, home = _resolve_sonovel_home(so_novel_cmd, so_novel_home)
    config_file = home / "config.ini"
    if not config_file.exists():
        raise ConfigError(f"so-novel config.ini not found at: {config_file}")

    download_dir = _read_sonovel_download_dir(config_file, home)
    download_dir.mkdir(parents=True, exist_ok=True)

    before_mtime = {
        p: p.stat().st_mtime
        for p in download_dir.glob("*.txt")
        if p.is_file()
    }
    started = time.time()

    full_cmd = [*cmd, "-u", source_url, "-e", "txt"]
    logger.info("Running so-novel command: %s (cwd=%s)", " ".join(full_cmd), home)

    process = await asyncio.create_subprocess_exec(
        *full_cmd,
        cwd=str(home),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={**os.environ, "TERM": os.environ.get("TERM", "xterm-256color")},
    )
    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(process.communicate(), timeout=timeout_seconds)
    except TimeoutError as exc:
        process.kill()
        await process.wait()
        raise ConfigError(f"so-novel command timed out after {timeout_seconds}s") from exc

    stdout = stdout_bytes.decode("utf-8", errors="replace")
    stderr = stderr_bytes.decode("utf-8", errors="replace")
    if process.returncode != 0:
        raise ConfigError(
            f"so-novel failed with exit code {process.returncode}\n"
            f"stdout:\n{stdout[-2000:]}\n"
            f"stderr:\n{stderr[-2000:]}"
        )

    after_files = [p for p in download_dir.glob("*.txt") if p.is_file()]
    candidates = [
        p for p in after_files
        if p.stat().st_mtime >= started - 1.0 and p.stat().st_size > 0
    ]
    if not candidates:
        for p in after_files:
            prev = before_mtime.get(p)
            now = p.stat().st_mtime
            if prev is None or now > prev + 0.2:
                candidates.append(p)

    if not candidates:
        raise ConfigError(
            f"so-novel finished but no output txt detected in {download_dir}. "
            "Check so-novel config.ini [download] download-path."
        )

    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    return SoNovelRunResult(
        output_txt=latest.resolve(),
        stdout=stdout,
        stderr=stderr,
        return_code=int(process.returncode),
    )


async def import_via_so_novel(
    source_url: str,
    session_factory: async_sessionmaker[AsyncSession],
    novel_title: str | None = None,
    *,
    so_novel_cmd: str = "sonovel",
    so_novel_home: str | None = None,
    timeout_seconds: int = 7200,
) -> int:
    """Download a novel with so-novel and import the generated txt file."""
    result = await _run_so_novel_download(
        source_url,
        so_novel_cmd=so_novel_cmd,
        so_novel_home=so_novel_home,
        timeout_seconds=timeout_seconds,
    )

    logger.info("so-novel output: %s", result.output_txt)
    novel_id = await import_local_novel(
        source=str(result.output_txt),
        session_factory=session_factory,
        novel_title=novel_title,
    )

    async with session_factory() as session:
        novel = await session.get(Novel, novel_id)
        if novel is not None:
            novel.source_url = source_url
            parsed = urlparse(source_url)
            novel.source_site = f"so-novel:{parsed.netloc or 'unknown'}"
        await session.commit()

    # Auto-enrich metadata (non-blocking)
    try:
        from src.modules.ingest.metadata import enrich_novel

        await enrich_novel(novel_id, session_factory)
    except Exception as exc:
        logger.warning("Auto-enrichment failed for novel %d: %s", novel_id, exc)

    return novel_id
