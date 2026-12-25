"""Lock and grade jobs, end to end, without the network."""
import json
from dataclasses import replace
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from app import jobs, live
from app.api.database import Database
from app.api.ledger import Ledger, LedgerRefused
from app.api.replay import backtest
from src.config import QCOLS
from src.data.build import hourly_price
from src.data.http import FetchError
from src.data.timeutils import hourly_index
from tests.app_helpers import fake_lock, set_clock

DAY = date(2026, 12, 24)


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


@pytest.fixture
def ledger(tmp_path) -> Ledger:
    book = Ledger(Database(tmp_path / "jobs.sqlite3"))
    set_clock(book, "2026-12-23 09:35:00")
    return book


@pytest.fixture
def prepared(monkeypatch) -> list[date]:
    calls = []

    def fake(day):
        calls.append(day)
        return fake_lock(day)

    monkeypatch.setattr(jobs, "prepare", fake)
    return calls


def test_lock_once_then_stand(ledger, prepared):
    assert jobs.lock(ledger, utc("2026-12-23 09:35")) == 0      # 10:35 in Paris
    assert jobs.lock(ledger, utc("2026-12-23 10:15")) == 0      # the 11:15 run changes nothing
    assert prepared == [DAY]
    assert jobs.lock(ledger, utc("2026-12-23 11:30")) == 0      # late, but the day is safely locked


def test_night_run_waits_for_missing_inputs(ledger, monkeypatch):
    gaps = {"missing_hours": {"nuclear": 3}}
    monkeypatch.setattr(jobs, "prepare", lambda day: replace(fake_lock(day), data_notes=gaps))
    set_clock(ledger, "2026-12-23 00:35:00")
    assert jobs.lock(ledger, utc("2026-12-23 00:35")) == 0      # 01:35 in Paris: a later run can do better
    assert not ledger.is_locked(DAY)
    set_clock(ledger, "2026-12-23 09:35:00")
    assert jobs.lock(ledger, utc("2026-12-23 09:35")) == 0
    assert ledger.is_locked(DAY) and ledger.day(DAY)["data_notes"] == gaps


def test_night_run_locks_a_complete_forecast(ledger, prepared):
    set_clock(ledger, "2026-12-23 00:35:00")
    assert jobs.lock(ledger, utc("2026-12-23 00:35")) == 0
    assert ledger.is_locked(DAY)


def test_missed_gate_is_reported(ledger, prepared):
    assert jobs.lock(ledger, utc("2026-12-23 11:00")) == 1
    assert prepared == [] and not ledger.is_locked(DAY)


def test_job_overtaken_by_the_gate_is_refused_by_the_database(ledger, prepared):
    """The job starts in time, but the download drags on past noon."""
    set_clock(ledger, "2026-12-23 11:00:02")
    with pytest.raises(LedgerRefused, match="gate closed"):
        jobs.lock(ledger, utc("2026-12-23 10:55"))
    assert not ledger.is_locked(DAY)


def quarter_prices(day: date, hourly: np.ndarray) -> pd.Series:
    """15-minute prices whose hourly means are ``hourly``."""
    idx = hourly_index(str(day), str(day))
    steps = np.array([-3.0, -1.0, 1.0, 3.0])
    return pd.Series((hourly[:, None] + steps).ravel(), index=pd.date_range(idx[0], periods=4 * len(idx), freq="15min"))


def test_grade_uses_published_prices(ledger, prepared):
    jobs.lock(ledger, utc("2026-12-23 09:35"))
    row = ledger.day(DAY)
    q = np.array([[h[c] for c in QCOLS] for h in row["forecast"]])
    actual = (q[:, 2] + np.r_[np.full(6, 25.0), np.full(18, 5.0)]).round(4)   # 6 hours above the band
    asked = []

    def fetch(start, end, zones):
        asked.append((start, end, zones))
        return {"price_fr": quarter_prices(DAY, actual)}

    set_clock(ledger, "2026-12-23 13:30:00")
    assert jobs.grade(ledger, utc("2026-12-23 12:00"), fetch) == 0 and not asked     # 13:00: too early to ask
    assert jobs.grade(ledger, utc("2026-12-23 13:30"), fetch) == 0
    assert asked[0][2] == ("FR",)
    got = ledger.day(DAY)
    np.testing.assert_allclose(got["actual"], actual, atol=1e-4)
    assert got["mae"] == pytest.approx((6 * 25 + 18 * 5) / 24, abs=1e-3)
    assert (got["hours_covered"], got["n_hours"]) == (18, 24) and got["coverage_80"] == pytest.approx(0.75)
    e = actual[:, None] - q
    tau = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    assert got["pinball"] == pytest.approx(np.maximum(tau * e, (tau - 1) * e).mean())
    assert got["crps"] == pytest.approx(2 * got["pinball"])
    for k in ("lp", "cvar", "tou"):
        s = row[f"schedule_{k}"]
        c, d = np.array(s["charge"]), np.array(s["discharge"])
        assert got[f"pnl_{k}"] == pytest.approx(actual @ (d - c) - 5 * (c + d).sum(), abs=1e-6)
        assert got["pnl_oracle"] >= got[f"pnl_{k}"] - 1e-3


def test_incomplete_prices_are_not_graded(ledger, prepared):
    jobs.lock(ledger, utc("2026-12-23 09:35"))
    set_clock(ledger, "2026-12-24 17:00:00")
    partial = quarter_prices(DAY, np.full(24, 50.0)).iloc[:-2]
    assert jobs.grade(ledger, utc("2026-12-23 13:30"), lambda *_: {"price_fr": partial}) == 0
    assert jobs.grade(ledger, utc("2026-12-24 17:00"), lambda *_: {"price_fr": partial}) == 1   # overdue: alert
    assert ledger.ungraded() == [DAY]


def test_live_forecast_equals_backtest_and_ignores_the_future():
    """Same code path, same numbers, even when the download contains prices it must not see."""
    hourly, base = live.load_history()
    day = pd.Timestamp("2026-12-22")            # held by the history, but refitted here, not looked up
    got = live.calibrated(live.visible_at_gate(hourly, day), base, day, live.CFG)
    want = np.array([[h[c] for c in QCOLS] for h in backtest().day("2026-12-22")["forecast"]])
    np.testing.assert_allclose(got.loc[got["delivery_date"] == day, list(QCOLS)].to_numpy(), want, rtol=1e-6)
    seen = live.visible_at_gate(hourly, day)
    assert seen["delivery_date"].max() == day - live.DAY
    assert seen.loc[seen["delivery_date"] == day - live.DAY, "load"].isna().all()


def test_missing_eve_prices_stop_the_lock():
    hourly, _ = live.load_history()
    with pytest.raises(live.DataNotReady, match="incomplete"):
        live.input_notes(hourly.assign(price_fr=hourly["price_fr"].where(hourly["delivery_date"] < "2026-12-22")),
                         pd.Timestamp("2026-12-23"))


class Outage:
    """Stands in for PacedClient: Energy-Charts fails, SMARD serves weekly quarter-hour files."""

    asked: list[str] = []

    def __init__(self, **_): ...

    def get(self, url: str, params: dict) -> bytes:
        self.asked.append(url)
        if "energy-charts" in url:
            raise FetchError("HTTP 503")
        weeks = [int(pd.Timestamp(d, tz="Europe/Paris").timestamp() * 1000) for d in ("2026-12-14", "2026-12-21")]
        if url.endswith("index_quarterhour.json"):
            return json.dumps({"timestamps": weeks}).encode()
        week = int(url.rsplit("_", 1)[1].removesuffix(".json"))
        return json.dumps({"series": [[week + i * 900_000, i % 4] for i in range(7 * 96)]}).encode()


def test_prices_come_from_smard_when_energy_charts_is_down(monkeypatch):
    monkeypatch.setattr(live, "PacedClient", Outage)
    out = live.fetch_prices(pd.Timestamp("2026-12-19"), pd.Timestamp("2026-12-24"))
    assert set(out) == {"price_fr", "price_de_lu", "price_be"}      # SMARD has no Spanish price
    hourly = hourly_price(out["price_fr"])["price"]
    assert hourly.index.equals(hourly_index("2026-12-19", "2026-12-24"))
    assert (hourly == 1.5).all()
    assert sum("energy-charts" in u for u in Outage.asked) == 1     # one failure is enough to switch
    assert all(s.empty for s in live._fetch_forecasts(pd.Timestamp("2026-12-19"), pd.Timestamp("2026-12-24")).values())


def test_missing_wind_forecasts_do_not_hold_back_a_night_run(ledger, monkeypatch):
    notes = {"missing_hours": {"price_es": 24, "fc_solar": 24}}
    monkeypatch.setattr(jobs, "prepare", lambda day: replace(fake_lock(day), data_notes=notes))
    set_clock(ledger, "2026-12-23 00:35:00")
    assert jobs.lock(ledger, utc("2026-12-23 00:35")) == 0
    assert ledger.is_locked(DAY)
