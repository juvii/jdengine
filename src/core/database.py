"""Async SQLAlchemy engine and session factory for SQLite."""

import logging
from pathlib import Path

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from src.core.models import Base

_engine = None
_session_factory = None
logger = logging.getLogger(__name__)

# Additive SQLite migrations for legacy databases created before new fields existed.
_SQLITE_COLUMN_MIGRATIONS: dict[str, dict[str, str]] = {
    "chapters": {
        "cache_hit_tokens": "INTEGER NOT NULL DEFAULT 0",
        "cache_miss_tokens": "INTEGER NOT NULL DEFAULT 0",
        "translation_cost_usd": "FLOAT NOT NULL DEFAULT 0.0",
        "glossary_extracted": "BOOLEAN NOT NULL DEFAULT 0",
        "extraction_error": "TEXT NOT NULL DEFAULT ''",
        "proofread_at": "DATETIME",
        "proofread_model": "TEXT NOT NULL DEFAULT ''",
    },
    "novels": {
        "arc_summary": "TEXT NOT NULL DEFAULT ''",
        "arc_summary_chapter": "INTEGER NOT NULL DEFAULT 0",
        "postprocess_ready": "BOOLEAN NOT NULL DEFAULT 0",
        "postprocess_last_run_id": "INTEGER NOT NULL DEFAULT 0",
        "postprocess_updated_at": "DATETIME",
        "genre_original": "TEXT NOT NULL DEFAULT ''",
        "genre_translated": "TEXT NOT NULL DEFAULT ''",
        "synopsis_original": "TEXT NOT NULL DEFAULT ''",
        "synopsis_translated": "TEXT NOT NULL DEFAULT ''",
        "cover_url": "TEXT NOT NULL DEFAULT ''",
        "cover_local_path": "TEXT NOT NULL DEFAULT ''",
        "word_count": "INTEGER NOT NULL DEFAULT 0",
        "completion_status": "TEXT NOT NULL DEFAULT ''",
        "author_romanized": "TEXT NOT NULL DEFAULT ''",
        "genre_profile": "TEXT NOT NULL DEFAULT ''",
    },
    "glossary_entries": {
        "extraction_stage": "TEXT NOT NULL DEFAULT ''",
        "extraction_provider": "TEXT NOT NULL DEFAULT ''",
        "extraction_model": "TEXT NOT NULL DEFAULT ''",
        "corpus_frequency": "INTEGER NOT NULL DEFAULT 0",
        "reviewed": "BOOLEAN NOT NULL DEFAULT 0",
        "review_provider": "TEXT NOT NULL DEFAULT ''",
    },
    "raw_extraction_terms": {
        "suggested": "TEXT",
        "category_suggested": "TEXT",
        "pinyin": "TEXT",
        "context_en": "TEXT",
    },
}


def _set_sqlite_pragmas(dbapi_connection, connection_record):
    """Configure SQLite for concurrent async access."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA cache_size=-64000")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.close()


def _apply_sqlite_schema_migrations(sync_conn) -> None:
    """Apply lightweight additive migrations for existing SQLite tables."""
    if sync_conn.dialect.name != "sqlite":
        return

    for table_name, column_defs in _SQLITE_COLUMN_MIGRATIONS.items():
        rows = sync_conn.exec_driver_sql(f"PRAGMA table_info({table_name})").fetchall()
        if not rows:
            continue

        existing_columns = {row[1] for row in rows}
        for column_name, column_ddl in column_defs.items():
            if column_name in existing_columns:
                continue

            sync_conn.exec_driver_sql(
                f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_ddl}"
            )
            logger.info("Applied DB migration: %s.%s", table_name, column_name)


def _migrate_raw_term_unique_constraint(sync_conn) -> None:
    """Migrate raw_extraction_terms unique constraint from (novel_id, source_term)
    to (novel_id, source_term, chapter_number) to support per-chapter smart extractions."""
    if sync_conn.dialect.name != "sqlite":
        return

    rows = sync_conn.exec_driver_sql("PRAGMA table_info(raw_extraction_terms)").fetchall()
    if not rows:
        return  # table doesn't exist yet, create_all will handle it

    # Check unique indices by inspecting actual columns, not names
    # (SQLite auto-generated names like sqlite_autoindex_* don't match custom names)
    idx_rows = sync_conn.exec_driver_sql(
        "PRAGMA index_list(raw_extraction_terms)"
    ).fetchall()

    has_old_2col = False
    has_new_3col = False
    for idx_row in idx_rows:
        if not idx_row[3] == "u":  # only check unique indices
            continue
        cols_rows = sync_conn.exec_driver_sql(
            f'PRAGMA index_info("{idx_row[1]}")'
        ).fetchall()
        col_names = {r[2] for r in cols_rows}
        if col_names == {"novel_id", "source_term"}:
            has_old_2col = True
        elif col_names == {"novel_id", "source_term", "chapter_number"}:
            has_new_3col = True

    if has_new_3col or not has_old_2col:
        return  # already migrated or fresh DB

    logger.info("Migrating raw_extraction_terms unique constraint to include chapter_number")
    existing_cols = {r[1] for r in rows}
    sync_conn.exec_driver_sql("DROP TABLE IF EXISTS raw_extraction_terms_new")
    sync_conn.exec_driver_sql("""
        CREATE TABLE raw_extraction_terms_new (
            id INTEGER PRIMARY KEY,
            novel_id INTEGER NOT NULL REFERENCES novels(id) ON DELETE CASCADE,
            source_term VARCHAR(200) NOT NULL,
            context_zh TEXT NOT NULL DEFAULT '',
            chapter_number INTEGER NOT NULL DEFAULT 0,
            extraction_provider VARCHAR(64) NOT NULL DEFAULT '',
            extraction_model VARCHAR(160) NOT NULL DEFAULT '',
            suggested VARCHAR(200),
            category_suggested VARCHAR(32),
            pinyin VARCHAR(200),
            context_en TEXT,
            created_at DATETIME NOT NULL DEFAULT (CURRENT_TIMESTAMP),
            UNIQUE (novel_id, source_term, chapter_number)
        )
    """)
    # Only copy columns that exist in the old table (new columns get NULLs)
    base_cols = ["id", "novel_id", "source_term", "context_zh", "chapter_number",
                 "extraction_provider", "extraction_model", "created_at"]
    optional_cols = ["suggested", "category_suggested", "pinyin", "context_en"]
    copy_cols = base_cols + [c for c in optional_cols if c in existing_cols]
    col_list = ", ".join(copy_cols)
    sync_conn.exec_driver_sql(f"""
        INSERT INTO raw_extraction_terms_new ({col_list})
        SELECT {col_list}
        FROM raw_extraction_terms
    """)
    sync_conn.exec_driver_sql("DROP TABLE raw_extraction_terms")
    sync_conn.exec_driver_sql(
        "ALTER TABLE raw_extraction_terms_new RENAME TO raw_extraction_terms"
    )
    sync_conn.exec_driver_sql(
        "CREATE INDEX ix_raw_term_novel_id ON raw_extraction_terms(novel_id)"
    )
    logger.info("Migrated raw_extraction_terms unique constraint")


async def init_db(db_path: str = "./data/babel.db") -> async_sessionmaker[AsyncSession]:
    """Initialize the database engine and create tables.

    Returns the async session factory for use throughout the app.
    """
    global _engine, _session_factory

    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    _engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        echo=False,
        pool_size=20,
        max_overflow=30,
    )

    event.listens_for(_engine.sync_engine, "connect")(_set_sqlite_pragmas)

    async with _engine.begin() as conn:
        await conn.run_sync(_migrate_raw_term_unique_constraint)
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_apply_sqlite_schema_migrations)

    _session_factory = async_sessionmaker(_engine, expire_on_commit=False)
    return _session_factory


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Get the session factory. Must call init_db first."""
    if _session_factory is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    return _session_factory


async def close_db():
    """Dispose of the engine connection pool."""
    global _engine, _session_factory
    if _engine:
        await _engine.dispose()
        _engine = None
        _session_factory = None
