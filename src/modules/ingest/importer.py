"""Unified import dispatcher."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.exceptions import ConfigError
from src.modules.ingest.local_files import import_local_novel
from src.modules.ingest.so_novel import import_via_so_novel, is_http_url_source

SUPPORTED_SITES = {"auto", "local", "sonovel"}


def resolve_import_site(source: str, site: str = "auto") -> str:
    selected = (site or "auto").strip().lower()
    if selected not in SUPPORTED_SITES:
        supported = ", ".join(sorted(SUPPORTED_SITES))
        raise ConfigError(f"Unknown import site '{site}'. Supported values: {supported}")
    if selected == "auto":
        return "sonovel" if is_http_url_source(source) else "local"
    return selected


async def import_novel(
    source: str,
    session_factory: async_sessionmaker[AsyncSession],
    novel_title: str | None = None,
    *,
    site: str = "auto",
    so_novel_cmd: str = "sonovel",
    so_novel_home: str | None = None,
    so_novel_timeout_seconds: int = 7200,
) -> int:
    selected = resolve_import_site(source, site)
    if selected == "local":
        return await import_local_novel(
            source=source,
            session_factory=session_factory,
            novel_title=novel_title,
        )
    if selected == "sonovel":
        return await import_via_so_novel(
            source_url=source,
            session_factory=session_factory,
            novel_title=novel_title,
            so_novel_cmd=so_novel_cmd,
            so_novel_home=so_novel_home,
            timeout_seconds=so_novel_timeout_seconds,
        )
    raise ConfigError(f"Unsupported import site: {selected}")
