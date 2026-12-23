"""Track record: graded live days, or the backtest as a labelled preview until there are some."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

from app.api.clock import gate_closure
from app.api.replay import PLANS, backtest

ROLLING_DAYS = 30


def with_running_totals(days: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add cumulative PnL per strategy and coverage over the last 30 graded days (weighted by hours)."""
    totals = dict.fromkeys(PLANS, 0.0)
    out = []
    for i, day in enumerate(days):
        for p in PLANS:
            totals[p] += day[f"pnl_{p}"]
        window = days[max(0, i - ROLLING_DAYS + 1):i + 1]
        coverage = sum(d["hours_covered"] for d in window) / sum(d["n_hours"] for d in window)
        out.append({**day, **{f"cum_{p}": round(v, 2) for p, v in totals.items()},
                    "rolling_coverage": round(coverage, 4), "rolling_days": len(window)})
    return out


def summary(days: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not days:
        return None
    hours = sum(d["n_hours"] for d in days)
    pnl = {p: sum(d[f"pnl_{p}"] for d in days) for p in PLANS}

    def per_hour(metric: str) -> float:
        return sum(d[metric] * d["n_hours"] for d in days) / hours

    return {"days": len(days), "hours": hours, "mae": per_hour("mae"), "pinball": per_hour("pinball"),
            "crps": per_hour("crps"), "coverage_80": sum(d["hours_covered"] for d in days) / hours,
            "pnl": pnl, "share_of_oracle": {p: pnl[p] / pnl["oracle"] if pnl["oracle"] > 0 else None for p in PLANS}}


def missed_days(locked: list[dict[str, Any]], now: datetime) -> list[str]:
    """Days since the first lock whose auction closed without a locked forecast. Gaps stay visible."""
    if not locked:
        return []
    have = {r["delivery_date"] for r in locked}
    day, out = date.fromisoformat(locked[0]["delivery_date"]), []
    while gate_closure(day) <= now:
        if day.isoformat() not in have:
            out.append(day.isoformat())
        day += timedelta(days=1)
    return out


def build(locked: list[dict[str, Any]], now: datetime, view: str) -> dict[str, Any]:
    """``view`` is "auto" (live once a day is graded) or "backtest"."""
    graded = [r for r in locked if r["graded_at"]]
    live = bool(graded) and view != "backtest"
    days = graded if live else backtest().days
    return {"mode": "live" if live else "backtest", "has_live": bool(graded), "summary": summary(days),
            "days": with_running_totals(days), "pending": [r for r in locked if not r["graded_at"]],
            "missed": missed_days(locked, now), "rolling_days": ROLLING_DAYS}
