"""``daily_forecasts_ledger``: forecasts locked before gate closure, graded once afterwards.

The rules live in the database, as triggers, so no client can break them by accident:

* a forecast for delivery day D is refused at or after 12:00 Europe/Paris on D-1;
* the lock time is the database server's clock, never a value sent by the client;
* locked rows and grades cannot be updated, replaced or deleted;
* a grade is refused before 13:30 Europe/Paris on D-1, and without a locked forecast.

Grades sit in their own table, so the ledger row is never touched again. Each row carries the SHA-256 of
its content. The lock job prints it, which leaves a second record outside the database.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.api.database import Database

LEDGER, GRADES = "daily_forecasts_ledger", "daily_grades"
PAYLOAD = ("model_version", "battery", "forecast", "schedule_lp", "schedule_cvar", "schedule_tou", "scenarios",
           "data_notes")
METRICS = ("n_hours", "hours_covered", "mae", "pinball", "crps", "coverage_80", "pnl_lp", "pnl_cvar", "pnl_tou",
           "pnl_oracle")


class LedgerRefused(RuntimeError):
    """The database refused the write: gate closed, row already locked, or too early to grade."""


def _tables(timestamp: str, default: str) -> list[str]:
    payload = ",\n".join(f"    {c} TEXT NOT NULL" for c in PAYLOAD)
    metrics = ",\n".join(f"    {c} {'INTEGER' if c in METRICS[:2] else 'DOUBLE PRECISION'} NOT NULL" for c in METRICS)
    return [
        f"""CREATE TABLE IF NOT EXISTS {LEDGER} (
    delivery_date DATE PRIMARY KEY,
    locked_at {timestamp} NOT NULL DEFAULT ({default}),
{payload},
    payload_sha256 TEXT NOT NULL CHECK (length(payload_sha256) = 64)
)""",
        f"""CREATE TABLE IF NOT EXISTS {GRADES} (
    delivery_date DATE PRIMARY KEY REFERENCES {LEDGER} (delivery_date),
    graded_at {timestamp} NOT NULL DEFAULT ({default}),
    actual TEXT NOT NULL,
    schedule_oracle TEXT NOT NULL,
{metrics}
)""",
    ]


def postgres_schema(clock: str = "clock_timestamp()") -> list[str]:
    """``clock`` is only changed by the tests, to stand on either side of a deadline."""
    out = _tables("TIMESTAMPTZ", clock)
    for table, column, time_of_day, refuse_when, message in (
        (LEDGER, "locked_at", "12:00", ">=", "gate closed at 12:00 Europe/Paris on D-1"),
        (GRADES, "graded_at", "13:30", "<", "prices are not published before 13:30 Europe/Paris on D-1"),
    ):
        out += [
            f"""CREATE OR REPLACE FUNCTION {table}_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP <> 'INSERT' THEN
        RAISE EXCEPTION USING ERRCODE = 'check_violation', MESSAGE = '{table} is immutable';
    END IF;
    NEW.{column} := {clock};
    IF NEW.{column} {refuse_when} ((NEW.delivery_date - 1) + time '{time_of_day}') AT TIME ZONE 'Europe/Paris' THEN
        RAISE EXCEPTION USING ERRCODE = 'check_violation', MESSAGE = '{message}';
    END IF;
    RETURN NEW;
END $$""",
            f"""CREATE OR REPLACE TRIGGER {table}_rows BEFORE INSERT OR UPDATE OR DELETE ON {table}
FOR EACH ROW EXECUTE FUNCTION {table}_guard()""",
            f"""CREATE OR REPLACE TRIGGER {table}_truncate BEFORE TRUNCATE ON {table}
FOR EACH STATEMENT EXECUTE FUNCTION {table}_guard()""",
        ]
    return out


def sqlite_deadline(day: str, winter_utc: str, summer_utc: str) -> str:
    """Julian day of a Paris wall-clock time on D-1. SQLite has no time zones, so the EU rule is spelled out:
    summer time runs from the last Sunday of March to the last Sunday of October."""
    eve = f"date({day}, '-1 day')"
    year = f"strftime('%Y', {eve})"
    return (f"julianday({eve} || CASE WHEN {eve} >= date({year} || '-03-25', 'weekday 0') "
            f"AND {eve} < date({year} || '-10-25', 'weekday 0') THEN ' {summer_utc}' ELSE ' {winter_utc}' END)")


def sqlite_schema(clock: str = "'now'") -> list[str]:
    out = _tables("TEXT", f"strftime('%Y-%m-%dT%H:%M:%fZ', {clock})")
    now = f"julianday({clock})"
    for table, column, winter, summer, refuse_when, message, extra in (
        (LEDGER, "locked_at", "11:00", "10:00", ">=", "gate closed at 12:00 Europe/Paris on D-1", ""),
        (GRADES, "graded_at", "12:30", "11:30", "<", "prices are not published before 13:30 Europe/Paris on D-1",
         f"SELECT RAISE(ABORT, 'no locked forecast for this day') WHERE NOT EXISTS "
         f"(SELECT 1 FROM {LEDGER} WHERE delivery_date = NEW.delivery_date);"),
    ):
        out += [f"DROP TRIGGER IF EXISTS {table}_{op}" for op in ("insert", "update", "delete")]
        # INSERT OR REPLACE deletes the old row without firing the delete trigger, hence the EXISTS check.
        out += [
            f"""CREATE TRIGGER {table}_insert BEFORE INSERT ON {table} BEGIN
    SELECT RAISE(ABORT, '{table} is immutable') WHERE EXISTS
        (SELECT 1 FROM {table} WHERE delivery_date = NEW.delivery_date);
    SELECT RAISE(ABORT, 'delivery_date must be an ISO date') WHERE NEW.delivery_date IS NOT date(NEW.delivery_date);
    SELECT RAISE(ABORT, '{column} is set by the database')
        WHERE coalesce(abs(julianday(NEW.{column}) - {now}) > 1.0 / 86400, 1);
    SELECT RAISE(ABORT, '{message}') WHERE {now} {refuse_when} {sqlite_deadline('NEW.delivery_date', winter, summer)};
    {extra}
END""",
            *(f"""CREATE TRIGGER {table}_{op} BEFORE {op.upper()} ON {table} BEGIN
    SELECT RAISE(ABORT, '{table} is immutable');
END""" for op in ("update", "delete")),
        ]
    return out


def canonical(value: Any) -> str:
    """Stable JSON text, so that a hash can be recomputed from the stored row."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def content_hash(delivery_date: str, row: dict[str, str]) -> str:
    joined = "\n".join([delivery_date, *(row[c] for c in PAYLOAD)])
    return hashlib.sha256(joined.encode()).hexdigest()


@dataclass(frozen=True)
class Lock:
    """Everything decided before the auction. All fields but the first two are JSON-ready."""

    delivery_date: date
    model_version: str
    battery: dict[str, float]
    forecast: list[dict[str, Any]]      # one entry per delivery hour: utc, hour_local, q10..q90, p_negative
    schedule_lp: dict[str, list[float]]
    schedule_cvar: dict[str, list[float]]
    schedule_tou: dict[str, list[float]]
    scenarios: list[list[float]]
    data_notes: dict[str, Any]

    def row(self) -> dict[str, str]:
        row = {c: canonical(getattr(self, c)) for c in PAYLOAD if c != "model_version"}
        row["model_version"] = self.model_version
        day = self.delivery_date.isoformat()
        return {"delivery_date": day, **row, "payload_sha256": content_hash(day, row)}


def _iso_utc(value: Any) -> str:
    """Timestamps come back as datetimes from Postgres and as ISO text from SQLite."""
    moment = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class Ledger:
    def __init__(self, database: Database) -> None:
        self.database = database

    def create_schema(self, clock: str | None = None) -> None:
        build = postgres_schema if self.database.dialect == "postgresql" else sqlite_schema
        self.database.run_ddl(build(clock) if clock else build())

    def exists(self) -> bool:
        return self.database.has_table(LEDGER) and self.database.has_table(GRADES)

    def _insert(self, table: str, row: dict[str, Any]) -> None:
        columns = ", ".join(row)
        values = ", ".join(f":{c}" for c in row)
        try:
            with self.database.transaction() as connection:
                connection.execute(text(f"INSERT INTO {table} ({columns}) VALUES ({values})"), row)
        except IntegrityError as exc:
            raise LedgerRefused(str(exc.orig).splitlines()[0]) from exc

    def lock(self, lock: Lock) -> str:
        """Store a forecast and return its content hash."""
        row = lock.row()
        self._insert(LEDGER, row)
        return row["payload_sha256"]

    def grade(self, delivery_date: date, actual: list[float], schedule_oracle: dict[str, list[float]],
              metrics: dict[str, float]) -> None:
        self._insert(GRADES, {"delivery_date": delivery_date.isoformat(), "actual": canonical(actual),
                              "schedule_oracle": canonical(schedule_oracle), **{m: metrics[m] for m in METRICS}})

    def is_locked(self, delivery_date: date) -> bool:
        with self.database.transaction() as connection:
            return connection.execute(text(f"SELECT 1 FROM {LEDGER} WHERE delivery_date = :d"),
                                      {"d": delivery_date.isoformat()}).first() is not None

    def ungraded(self) -> list[date]:
        query = (f"SELECT l.delivery_date FROM {LEDGER} l LEFT JOIN {GRADES} g ON g.delivery_date = l.delivery_date "
                 "WHERE g.delivery_date IS NULL ORDER BY l.delivery_date")
        with self.database.transaction() as connection:
            return [date.fromisoformat(str(d)) for (d,) in connection.execute(text(query))]

    def day(self, delivery_date: date | None = None) -> dict[str, Any] | None:
        """One locked day with its grade, decoded; the latest delivery day by default."""
        where = "WHERE l.delivery_date = :d" if delivery_date else ""
        query = (f"SELECT l.*, g.graded_at, g.actual, g.schedule_oracle, {', '.join('g.' + m for m in METRICS)} "
                 f"FROM {LEDGER} l LEFT JOIN {GRADES} g ON g.delivery_date = l.delivery_date {where} "
                 "ORDER BY l.delivery_date DESC LIMIT 1")
        with self.database.transaction() as connection:
            found = connection.execute(text(query), {"d": delivery_date.isoformat()} if delivery_date else {})
            row = found.mappings().first()
        if row is None:
            return None
        out = dict(row)
        out["delivery_date"] = str(out["delivery_date"])
        out["hash_ok"] = content_hash(out["delivery_date"], out) == out["payload_sha256"]
        out["locked_at"] = _iso_utc(out["locked_at"])
        out["graded_at"] = _iso_utc(out["graded_at"]) if out["graded_at"] else None
        for c in (*PAYLOAD[1:], "actual", "schedule_oracle"):
            out[c] = json.loads(out[c]) if out[c] else None
        return out

    def summary(self) -> list[dict[str, Any]]:
        """Every locked day without its bulky columns, oldest first."""
        query = (f"SELECT l.delivery_date, l.locked_at, l.model_version, l.payload_sha256, g.graded_at, "
                 f"{', '.join('g.' + m for m in METRICS)} FROM {LEDGER} l "
                 f"LEFT JOIN {GRADES} g ON g.delivery_date = l.delivery_date ORDER BY l.delivery_date")
        with self.database.transaction() as connection:
            rows = [dict(r) for r in connection.execute(text(query)).mappings()]
        for r in rows:
            r["delivery_date"] = str(r["delivery_date"])
            r["locked_at"] = _iso_utc(r["locked_at"])
            r["graded_at"] = _iso_utc(r["graded_at"]) if r["graded_at"] else None
        return rows

    def counts(self) -> dict[str, Any]:
        with self.database.transaction() as connection:
            locked, last = connection.execute(text(f"SELECT count(*), max(locked_at) FROM {LEDGER}")).one()
            graded = connection.execute(text(f"SELECT count(*) FROM {GRADES}")).scalar_one()
        return {"locked_days": locked, "graded_days": graded, "last_locked_at": _iso_utc(last) if last else None}
