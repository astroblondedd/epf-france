"""One small database layer for Postgres (``DATABASE_URL``) and SQLite (local fallback)."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Connection, NullPool, create_engine, inspect, make_url, text

LOCK_ID = 24122027  # arbitrary, identifies this app's Postgres advisory lock


class Database:
    def __init__(self, target: str | Path) -> None:
        """``target`` is a Postgres URL or the path of an SQLite file."""
        if isinstance(target, Path):
            target.parent.mkdir(parents=True, exist_ok=True)
            self._engine = create_engine(f"sqlite:///{target}", poolclass=NullPool, connect_args={"timeout": 10})
        else:
            url = make_url(target)
            if not url.drivername.startswith("postgres"):
                raise ValueError("DATABASE_URL must be a Postgres URL")
            # Neon's pooler does not keep prepared statements, and it drops idle connections.
            self._engine = create_engine(
                url.set(drivername="postgresql+psycopg"), pool_size=2, max_overflow=2, pool_pre_ping=True,
                pool_recycle=240, hide_parameters=True,
                connect_args={"prepare_threshold": None, "connect_timeout": 15})

    @property
    def dialect(self) -> str:
        return self._engine.dialect.name

    @contextmanager
    def transaction(self) -> Iterator[Connection]:
        """Commit on success, roll back on error."""
        with self._engine.begin() as connection:
            yield connection

    def run_ddl(self, statements: Iterable[str]) -> None:
        """Run schema statements in one transaction, one process at a time."""
        with self._engine.connect() as connection:
            if self.dialect == "postgresql":
                connection.execute(text("SELECT pg_advisory_xact_lock(:id)"), {"id": LOCK_ID})
            else:
                connection.exec_driver_sql("BEGIN IMMEDIATE")
            for statement in statements:
                connection.exec_driver_sql(statement)
            connection.commit()

    def has_table(self, name: str) -> bool:
        with self._engine.connect() as connection:
            return inspect(connection).has_table(name)

    def close(self) -> None:
        self._engine.dispose()
