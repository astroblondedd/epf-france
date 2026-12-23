"""HTTP API: health, desk, what-if and track record."""
from datetime import date, datetime, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import main
from app.api.database import Database
from app.api.ledger import METRICS, Ledger
from app.api.replay import PRESETS, backtest
from app.api.track_record import missed_days
from src.optimization.settlement import Schedule
from tests.app_helpers import as_json, fake_lock, set_clock

DAY = date(2026, 12, 24)


@pytest.fixture
def ledger(tmp_path, monkeypatch) -> Ledger:
    book = Ledger(Database(tmp_path / "api.sqlite3"))
    monkeypatch.setattr(main, "ledger", lambda: book)
    return book


@pytest.fixture
def client(ledger) -> TestClient:
    return TestClient(main.app)


def lock_and_grade(ledger: Ledger, grade: bool = True) -> None:
    set_clock(ledger, "2026-12-23 09:30:00")
    lock = fake_lock(DAY)
    ledger.lock(lock)
    if grade:
        set_clock(ledger, "2026-12-23 13:30:00")
        metrics = {m: 100.0 for m in METRICS} | {"n_hours": 24, "hours_covered": 18, "coverage_80": 0.75}
        ledger.grade(DAY, [h["q50"] for h in lock.forecast],
                     as_json(Schedule(np.zeros(24), np.zeros(24), np.full(25, 10.0))), metrics)


def test_health_reports_database(client, ledger):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["database"]["backend"] == "sqlite"
    assert body["database"]["ledger_ready"] is False
    lock_and_grade(ledger)
    db = client.get("/health").json()["database"]
    assert (db["locked_days"], db["graded_days"]) == (1, 1)


def test_health_is_503_when_the_database_is_down_and_leaks_nothing(client, monkeypatch):
    down = Ledger(Database("postgresql://someone:secret-word@127.0.0.1:1/none"))
    monkeypatch.setattr(main, "ledger", lambda: down)
    answer = client.get("/health")
    assert answer.status_code == 503 and answer.json()["status"] == "degraded"
    assert answer.json()["database"]["connected"] is False
    assert "secret-word" not in answer.text and "127.0.0.1" not in answer.text
    assert client.get("/api/desk").status_code == 503


def test_desk_falls_back_to_labelled_backtest_then_shows_the_lock(client, ledger):
    day = client.get("/api/desk").json()["day"]
    assert day["status"] == "backtest" and day["locked_at"] is None and day["delivery_date"] == backtest().last
    lock_and_grade(ledger, grade=False)
    day = client.get("/api/desk").json()["day"]
    assert day["status"] == "locked" and day["hash_ok"] and day["hours"][0]["actual"] is None
    assert day["plans"]["cvar"]["pnl"] is None and "oracle" not in day["plans"]
    assert len(day["hours"]) == 24 and len(day["plans"]["lp"]["soc_pct"]) == 25


def test_presets_quote_the_data(client):
    hours = {p["date"]: client.get(f"/api/days/{p['date']}").json()["hours"] for p in PRESETS}
    price = {d: [h["actual"] for h in hs] for d, hs in hours.items()}
    assert round(min(price["2026-05-01"])) == -497
    assert hours["2026-05-01"][int(np.argmin(price["2026-05-01"]))]["label"] == "13:00"
    assert round(max(price["2025-01-20"])) == 473
    assert round(max(price["2026-05-10"])) == 86 and max(abs(p) for p in price["2026-05-10"][10:16]) < 1.5
    assert round(max(price["2026-12-03"])) == 771
    assert round(min(price["2026-04-26"])) == -413


@pytest.mark.parametrize("day, n", [("2024-03-31", 23), ("2026-10-25", 25), ("2026-05-01", 24)])
def test_day_lengths(client, day, n):
    body = client.get(f"/api/days/{day}").json()
    assert len(body["hours"]) == n and len(body["plans"]["cvar"]["charge"]) == n
    assert body["metrics"]["n_hours"] == n


def test_unknown_days(client):
    assert client.get("/api/days/2023-01-01").status_code == 404
    assert client.get("/api/days/tomorrow").status_code == 422


def what_if(client, **changes):
    return client.post("/api/dispatch/what-if", json={"delivery_date": "2026-05-01", **changes})


def test_what_if_defaults_return_the_stored_backtest(client):
    body = what_if(client).json()
    row = backtest().day("2026-05-01")
    for k in ("lp", "cvar", "tou", "oracle"):
        assert body["plans"][k]["pnl"] == pytest.approx(row[f"pnl_{k}"], abs=0.02)
        assert body["baseline"][k]["pnl"] == body["plans"][k]["pnl"]


def test_what_if_solves_the_requested_battery(client):
    p = {"power_mw": 20, "energy_mwh": 60, "round_trip_eff": 0.8, "degradation_eur_per_mwh": 2, "risk_lambda": 0.5}
    body = what_if(client, **p).json()
    price = np.array(backtest().day("2026-05-01")["actual"])
    for plan in body["plans"].values():
        c, d, soc = (np.array(plan[k]) for k in ("charge", "discharge", "soc_pct"))
        assert (c + d).max() <= 20 + 1e-3
        assert soc.min() >= 10 - 1e-2 and soc.max() <= 90 + 1e-2 and soc[0] == soc[-1] == 50
        assert d.sum() == pytest.approx(0.8 * c.sum(), abs=0.05)
        assert plan["pnl"] == pytest.approx(price @ (d - c) - 2 * (c + d).sum(), abs=2)
        assert plan["pnl"] <= body["plans"]["oracle"]["pnl"] + 1e-6
    assert body["plans"]["oracle"]["pnl"] > body["baseline"]["oracle"]["pnl"]


def test_more_risk_aversion_never_lowers_the_modelled_bad_case(client):
    runs = [client.post("/api/dispatch/what-if", json={"delivery_date": "2025-01-20", "risk_lambda": lam}).json()
            ["plans"]["cvar"] for lam in (0.0, 0.5, 5.0)]
    expected = [r["expected_pnl"] for r in runs]
    assert expected[0] >= expected[1] - 1e-6 >= expected[2] - 2e-6


@pytest.mark.parametrize("bad", [{"power_mw": 0}, {"energy_mwh": -5}, {"round_trip_eff": 1.2}, {"risk_lambda": -1},
                                 {"degradation_eur_per_mwh": 1e9}, {"delivery_date": "x"}])
def test_what_if_rejects_nonsense(client, bad):
    assert what_if(client, **bad).status_code == 422


def test_what_if_works_on_a_locked_day_before_prices_exist(client, ledger):
    lock_and_grade(ledger, grade=False)
    body = client.post("/api/dispatch/what-if", json={"delivery_date": str(DAY), "power_mw": 5}).json()
    assert body["plans"]["cvar"]["pnl"] is None and "oracle" not in body["plans"]


def test_track_record_is_labelled_backtest_until_a_day_is_graded(client, ledger):
    body = client.get("/api/track-record").json()
    assert body["mode"] == "backtest" and body["has_live"] is False
    table = {r["strategy"]: r for r in backtest().info["tables"]["dispatch_comparison"]}
    assert body["summary"]["days"] == table["oracle"]["days"]
    assert body["days"][-1]["cum_cvar"] == pytest.approx(table["stochastic_cvar"]["total_pnl_eur"], abs=10)
    assert body["summary"]["coverage_80"] == pytest.approx(0.7998, abs=1e-4)
    lock_and_grade(ledger, grade=False)
    body = client.get("/api/track-record").json()
    assert body["mode"] == "backtest" and len(body["pending"]) == 1


def test_track_record_switches_to_live(client, ledger):
    lock_and_grade(ledger)
    body = client.get("/api/track-record").json()
    assert body["mode"] == "live" and body["summary"]["days"] == 1
    assert body["days"][0]["rolling_coverage"] == 0.75 and body["days"][0]["payload_sha256"]
    assert client.get("/api/track-record?view=backtest").json()["mode"] == "backtest"


def test_missed_days_are_listed():
    locked = [{"delivery_date": d} for d in ("2026-12-24", "2026-12-26")]
    now = datetime(2026, 12, 27, 9, tzinfo=timezone.utc)      # the gate for the 28th is still open
    assert missed_days(locked, now) == ["2026-12-25", "2026-12-27"]


def test_methodology(client):
    body = client.get("/api/methodology").json()
    assert body["leakage"]["result"] == "PASS" and len(body["tables"]["forecast_comparison"]) == 4
