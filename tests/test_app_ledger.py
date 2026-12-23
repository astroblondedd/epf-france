"""The ledger's rules, checked against the database itself. SQLite always; Postgres with TEST_DATABASE_URL."""
import os
import uuid
from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, make_url, text
from sqlalchemy.exc import DBAPIError

from app.api.clock import gate_closure, grading_opens, next_delivery_day
from app.api.database import Database
from app.api.ledger import GRADES, LEDGER, METRICS, Ledger, LedgerRefused, content_hash, sqlite_deadline
from tests.app_helpers import fake_lock, set_clock

WINTER, SUMMER = date(2026, 12, 24), date(2026, 7, 15)
GRADE = {m: 1.0 for m in METRICS} | {"n_hours": 24, "hours_covered": 20}
FLAT = {"charge": [0.0], "discharge": [0.0], "soc": [10.0]}


@pytest.fixture(params=["sqlite", "postgres"])
def ledger(request, tmp_path):
    if request.param == "sqlite":
        yield Ledger(Database(tmp_path / "ledger.sqlite3"))
        return
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    schema = f"test_{uuid.uuid4().hex[:12]}"       # a throwaway schema: nothing else is touched
    target = make_url(url).set(drivername="postgresql+psycopg")
    admin = create_engine(target)
    with admin.begin() as c:
        c.execute(text(f"CREATE SCHEMA {schema}"))
    book = Ledger(Database(target.update_query_dict({"options": f"-csearch_path={schema}"})
                           .render_as_string(hide_password=False)))
    yield book
    book.database.close()
    with admin.begin() as c:
        c.execute(text(f"DROP SCHEMA {schema} CASCADE"))
    admin.dispose()


@pytest.mark.parametrize("day, last_ok, too_late", [
    (WINTER, "2026-12-23 10:59:59.900", "2026-12-23 11:00:00"),             # 12:00 CET
    (SUMMER, "2026-07-14 09:59:59.900", "2026-07-14 10:00:00"),             # 12:00 CEST
    (date(2026, 3, 30), "2026-03-29 09:59:59", "2026-03-29 10:00:00"),       # D-1 is the spring change
    (date(2026, 3, 29), "2026-03-28 10:59:59", "2026-03-28 11:00:00"),       # the day before it
    (date(2026, 10, 26), "2026-10-25 10:59:59", "2026-10-25 11:00:00"),      # D-1 is the autumn change
    (date(2026, 10, 25), "2026-10-24 09:59:59", "2026-10-24 10:00:00"),
])
def test_lock_only_before_noon_paris(ledger, day, last_ok, too_late):
    set_clock(ledger, too_late)
    with pytest.raises(LedgerRefused, match="gate closed"):
        ledger.lock(fake_lock(day))
    assert not ledger.is_locked(day)
    set_clock(ledger, last_ok)
    ledger.lock(fake_lock(day))
    assert ledger.is_locked(day)
    stored = datetime.fromisoformat(ledger.day(day)["locked_at"].replace("Z", "+00:00"))
    assert stored < gate_closure(day)


def test_real_clock_refuses_today_and_accepts_a_future_auction(ledger):
    ledger.create_schema()
    now = datetime.now(timezone.utc)
    with pytest.raises(LedgerRefused, match="gate closed"):
        ledger.lock(fake_lock(now.date()))
    future = next_delivery_day(now) + timedelta(days=1)
    ledger.lock(fake_lock(future))
    stored = datetime.fromisoformat(ledger.day(future)["locked_at"].replace("Z", "+00:00"))
    assert abs(stored - now) < timedelta(minutes=1)


def test_locked_rows_cannot_be_changed(ledger):
    set_clock(ledger, "2026-12-23 09:30:00")
    digest = ledger.lock(fake_lock(WINTER))
    with pytest.raises(LedgerRefused):                        # a second forecast, still before the gate
        ledger.lock(fake_lock(WINTER, level=90))
    row = fake_lock(WINTER, level=90).row()
    names, values = ", ".join(row), ", ".join(f":{c}" for c in row)
    attacks = [f"UPDATE {LEDGER} SET forecast = '[]'", f"UPDATE {LEDGER} SET locked_at = locked_at",
               f"DELETE FROM {LEDGER}"]
    if ledger.database.dialect == "sqlite":
        attacks += [f"INSERT OR REPLACE INTO {LEDGER} ({names}) VALUES ({values})"]
    else:
        attacks += [f"TRUNCATE {LEDGER} CASCADE", f"INSERT INTO {LEDGER} ({names}) VALUES ({values}) "
                    "ON CONFLICT (delivery_date) DO UPDATE SET forecast = excluded.forecast"]
    for sql in attacks:
        with pytest.raises(DBAPIError, match="immutable"), ledger.database.transaction() as c:
            c.execute(text(sql), row if "VALUES" in sql else {})
    stored = ledger.day(WINTER)
    assert stored["payload_sha256"] == digest and stored["hash_ok"]


def test_client_cannot_choose_the_lock_time(ledger):
    """A backdated timestamp is refused (SQLite) or replaced by the server clock (Postgres)."""
    set_clock(ledger, "2026-12-23 09:30:00")
    row = fake_lock(WINTER).row() | {"locked_at": "2026-12-01T00:00:00Z"}
    sql = f"INSERT INTO {LEDGER} ({', '.join(row)}) VALUES ({', '.join(f':{c}' for c in row)})"
    try:
        with ledger.database.transaction() as c:
            c.execute(text(sql), row)
    except DBAPIError as error:
        assert "set by the database" in str(error)
        assert not ledger.is_locked(WINTER)
    else:
        assert ledger.day(WINTER)["locked_at"] == "2026-12-23T09:30:00Z"


def test_grading_window_and_single_grade(ledger):
    set_clock(ledger, "2026-12-23 09:30:00")
    ledger.lock(fake_lock(WINTER))
    assert ledger.ungraded() == [WINTER]
    set_clock(ledger, "2026-12-23 12:29:59")                  # 13:29:59 in Paris
    with pytest.raises(LedgerRefused, match="13:30"):
        ledger.grade(WINTER, [1.0] * 24, FLAT, GRADE)
    set_clock(ledger, "2026-12-23 12:30:00")
    ledger.grade(WINTER, [1.0] * 24, FLAT, GRADE)
    with pytest.raises(LedgerRefused):
        ledger.grade(WINTER, [2.0] * 24, FLAT, GRADE)
    for sql in (f"UPDATE {GRADES} SET mae = 0", f"DELETE FROM {GRADES}"):
        with pytest.raises(DBAPIError, match="immutable"), ledger.database.transaction() as c:
            c.execute(text(sql))
    assert ledger.ungraded() == []
    assert ledger.day()["actual"] == [1.0] * 24
    assert ledger.counts() == {"locked_days": 1, "graded_days": 1, "last_locked_at": "2026-12-23T09:30:00Z"}


def test_no_grade_without_a_lock(ledger):
    set_clock(ledger, "2026-12-24 12:00:00")
    with pytest.raises(LedgerRefused):
        ledger.grade(WINTER, [1.0] * 24, FLAT, GRADE)


def test_schema_can_be_created_twice(ledger):
    ledger.create_schema()
    ledger.create_schema()
    assert ledger.exists() and ledger.counts()["locked_days"] == 0


def test_hash_detects_a_changed_forecast():
    row = fake_lock(WINTER).row()
    assert content_hash("2026-12-24", row) == row["payload_sha256"]
    assert content_hash("2026-12-24", row | {"forecast": row["forecast"].replace("60.0", "61.0", 1)}) != row["payload_sha256"]


def test_sqlite_daylight_saving_rule_matches_the_time_zone_database():
    """SQLite spells out the EU rule; compare it with zoneinfo on every day of ten years."""
    import sqlite3
    c = sqlite3.connect(":memory:")
    for i in range(3653):
        day = date(2024, 1, 1) + timedelta(days=i)
        for (winter, summer), instant in ((("11:00", "10:00"), gate_closure(day)), (("12:30", "11:30"), grading_opens(day))):
            got, want = c.execute(f"SELECT datetime({sqlite_deadline('?1', winter, summer)}), ?2",
                                  (day.isoformat(), instant.strftime("%Y-%m-%d %H:%M:%S"))).fetchone()
            assert got == want, day
