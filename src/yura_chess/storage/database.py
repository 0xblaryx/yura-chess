"""Engine and session management for the MariaDB backend."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from weakref import WeakKeyDictionary

import anyio
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.exc import DatabaseError, OperationalError
from sqlalchemy.orm import Session, sessionmaker

from yura_chess.settings import Settings
from yura_chess.storage.models import Base

logger = logging.getLogger(__name__)

REQUIRED_TABLES = frozenset(Base.metadata.tables)
_MARIADB_DEADLOCK_CODE = 1213
_MARIADB_DEADLOCK_MAX_ATTEMPTS = 5
_DEFAULT_DB_THREAD_LIMIT = 10
_DB_LIMITERS: WeakKeyDictionary[asyncio.AbstractEventLoop, anyio.CapacityLimiter] = WeakKeyDictionary()


def database_thread_limiter(session_factory: sessionmaker[Session] | None = None) -> anyio.CapacityLimiter:
    """Return a DB-only capacity limiter isolated from Stockfish's default threadpool."""
    loop = asyncio.get_running_loop()
    limiter = _DB_LIMITERS.get(loop)
    if limiter is not None:
        return limiter
    capacity = _DEFAULT_DB_THREAD_LIMIT
    kw = getattr(session_factory, "kw", None)
    bind = kw.get("bind") if isinstance(kw, dict) else None
    pool = getattr(bind, "pool", None)
    size_fn = getattr(pool, "size", None)
    max_overflow = getattr(pool, "_max_overflow", None)
    if callable(size_fn) and isinstance(max_overflow, int):
        raw_size = size_fn()
        if isinstance(raw_size, int) and raw_size > 0:
            capacity = max(2, min(raw_size + max(max_overflow, 0), 32))
    limiter = anyio.CapacityLimiter(capacity)
    _DB_LIMITERS[loop] = limiter
    return limiter


class SchemaMismatchError(RuntimeError):
    """The connected database does not carry the tables this build expects."""


def create_database_engine(settings: Settings) -> Engine:
    return create_engine(
        str(settings.database_url),
        pool_size=settings.database_pool_size,
        max_overflow=settings.database_max_overflow,
        pool_pre_ping=True,
        pool_recycle=settings.database_pool_recycle_seconds,
        future=True,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


@contextmanager
def session_scope(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    """One short transaction: commit on success, roll back on any error."""
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def run_transaction_with_deadlock_retry[T](
    session_factory: sessionmaker[Session],
    operation: Callable[[Session], T],
) -> T:
    """Run one short transaction, retrying transient MariaDB deadlocks in fresh sessions."""
    for attempt in range(_MARIADB_DEADLOCK_MAX_ATTEMPTS):
        try:
            with session_scope(session_factory) as session:
                result = operation(session)
            return result
        except OperationalError as error:
            if attempt == _MARIADB_DEADLOCK_MAX_ATTEMPTS - 1 or not _is_mariadb_deadlock(error):
                raise
            time.sleep(0.005 * (attempt + 1) + random.uniform(0.0, 0.01))
    raise AssertionError("deadlock retry loop did not return or raise")


async def run_transaction[T](
    session_factory: sessionmaker[Session],
    operation: Callable[[Session], T],
    *,
    retry_deadlock: bool = False,
) -> T:
    """Run one short synchronous transaction on the worker threadpool.

    Never yield a `Session` across an `await` or across threads: `operation`
    receives a fresh session inside the worker thread and must return only
    domain dataclasses, primitives, or fully materialized collections.
    """

    def execute() -> T:
        if retry_deadlock:
            return run_transaction_with_deadlock_retry(session_factory, operation)
        with session_scope(session_factory) as session:
            return operation(session)

    return await anyio.to_thread.run_sync(execute, limiter=database_thread_limiter(session_factory))


def _is_mariadb_deadlock(error: OperationalError) -> bool:
    arguments = getattr(error.orig, "args", ())
    return arguments[:1] == (_MARIADB_DEADLOCK_CODE,)


def check_connection(engine: Engine) -> None:
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))


def check_schema(engine: Engine) -> None:
    present = set(inspect(engine).get_table_names())
    missing = sorted(REQUIRED_TABLES - present)
    if missing:
        raise SchemaMismatchError(f"missing tables: {', '.join(missing)}")
    _check_revision(engine)


def _check_revision(engine: Engine) -> None:
    """Every table can be present while a column-adding migration is still unapplied."""
    directory = _migrations()
    if directory is None:
        return
    head = directory.get_current_head()
    if head is None:
        return
    try:
        with engine.connect() as connection:
            applied = list(connection.execute(text("SELECT version_num FROM alembic_version")).scalars().all())
    except DatabaseError as error:
        raise SchemaMismatchError("alembic_version is unreadable") from error
    if applied == [head]:
        return
    known = {revision.revision for revision in directory.walk_revisions()}
    if applied and not known.issuperset(applied):
        # A rollback swaps only the image, so the database stays one release ahead.
        logger.warning("database is at %s, ahead of this image at %s", applied, head)
        return
    raise SchemaMismatchError(f"schema revision {applied or 'none'} is behind {head}")


def _migrations() -> ScriptDirectory | None:
    directory = Path(__file__).resolve().parents[3] / "migrations"
    if not directory.is_dir():
        return None
    return ScriptDirectory(str(directory))
