"""Shared pieces for the web-app tests: a fake locked day and databases with a chosen clock."""
from __future__ import annotations

import re
from datetime import date

import numpy as np

from app.api.clock import day_hours
from app.api.ledger import Ledger, Lock
from src.config import CFG
from src.optimization.battery import Dispatcher
from src.optimization.settlement import Schedule


def set_clock(ledger: Ledger, moment: str) -> None:
    """Reinstall the real triggers with a fixed UTC time in place of the server clock."""
    if ledger.database.dialect == "postgresql":
        ledger.create_schema(f"TIMESTAMPTZ '{moment}+00'")
        return
    ledger.create_schema(f"'{moment}'")
    # CREATE TABLE IF NOT EXISTS keeps the first clock in the column default, so rewrite that too.
    with ledger.database.transaction() as c:
        c.exec_driver_sql("PRAGMA writable_schema = ON")
        for name, sql in c.exec_driver_sql("SELECT name, sql FROM sqlite_master WHERE type = 'table'").all():
            fixed = re.sub(r"(strftime\('%Y-%m-%dT%H:%M:%fZ', ')[^']*", rf"\g<1>{moment}", sql)
            c.exec_driver_sql("UPDATE sqlite_master SET sql = ? WHERE type = 'table' AND name = ?", (fixed, name))


def as_json(s: Schedule) -> dict[str, list[float]]:
    return {"charge": s.charge.tolist(), "discharge": s.discharge.tolist(), "soc": s.soc.tolist()}


def fake_lock(day: date, level: float = 60.0) -> Lock:
    hours = day_hours(day)
    h = np.arange(len(hours))
    q50 = level + 30 * np.sin((h - 6) / 24 * 4 * np.pi)
    forecast = [{"utc": t.strftime("%Y-%m-%dT%H:%MZ"), "hour_local": int(i % 24), "q10": m - 20, "q25": m - 8,
                 "q50": m, "q75": m + 8, "q90": m + 20, "p_negative": 0.01} for i, (t, m) in enumerate(zip(hours, q50))]
    scenarios = q50 + np.random.default_rng(0).normal(0, 12, (50, len(h)))
    lp = Dispatcher(CFG.battery)
    cvar = Dispatcher(CFG.battery, 50, CFG.risk_lambda)
    battery = {**CFG.battery.__dict__, "risk_lambda": CFG.risk_lambda, "cvar_alpha": CFG.cvar_alpha}
    return Lock(day, "test-model", battery, forecast, as_json(lp.solve(q50)),
                as_json(cvar.solve(scenarios.mean(0), scenarios)), as_json(lp.solve(np.roll(q50, 1))),
                scenarios.tolist(), {"missing_hours": {}})
