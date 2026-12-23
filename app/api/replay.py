"""Backtest days and locked days, in the one shape the charts read."""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from functools import cached_property, lru_cache
from typing import Any

import numpy as np

from app.api.clock import PARIS, day_hours
from app.api.settings import BUNDLE_DIR
from src.config import CFG, QCOLS, Battery
from src.optimization.settlement import Schedule, settle, simulate_soc

PLANS = ("lp", "cvar", "tou", "oracle")
DAY_METRICS = ("n_hours", "hours_covered", "mae", "pinball", "crps", "coverage_80")
BATTERY_FIELDS = tuple(Battery.__dataclass_fields__)
DEFAULT_BATTERY = {**asdict(CFG.battery), "risk_lambda": CFG.risk_lambda, "cvar_alpha": CFG.cvar_alpha}

# Days worth jumping to. Every figure quoted here is checked against the data in tests/test_app_api.py.
PRESETS = (
    {"date": "2026-05-01", "name": "May Day crash", "kind": "negative",
     "note": "Holiday demand of 38 GW on average met strong sun. The price fell to −497 EUR/MWh at 13:00."},
    {"date": "2025-01-20", "name": "Winter cold snap", "kind": "spike",
     "note": "Demand peaked at 82 GW while wind averaged 1.3 GW. The evening price reached 473 EUR/MWh."},
    {"date": "2026-05-10", "name": "Spring duck curve", "kind": "duck",
     "note": "A typical spring Sunday: prices near zero from 10:00 to 17:00, then an evening ramp to 86 EUR/MWh."},
    {"date": "2026-12-03", "name": "Highest price", "kind": "spike",
     "note": "The most expensive hour of the 2024–2026 test, 771 EUR/MWh, with wind averaging 2 GW."},
    {"date": "2026-04-26", "name": "April negative Sunday", "kind": "negative",
     "note": "The second-deepest crash, −413 EUR/MWh, five days before May Day."},
    {"date": "2025-10-01", "name": "First 15-minute day", "kind": "rule",
     "note": "The first auction with 15-minute products. Hourly prices are the mean of four quarters."},
)


class Backtest:
    """Read-only view of ``app/data/backtest.*``."""

    def __init__(self) -> None:
        self.info: dict[str, Any] = json.loads((BUNDLE_DIR / "backtest.json").read_text("utf-8"))
        self.days: list[dict[str, Any]] = self.info["days"]
        self._position = {d["delivery_date"]: i for i, d in enumerate(self.days)}

    @cached_property
    def _arrays(self) -> dict[str, np.ndarray]:
        with np.load(BUNDLE_DIR / "backtest.npz") as z:
            return {k: z[k] for k in z.files}

    @property
    def first(self) -> str:
        return self.days[0]["delivery_date"]

    @property
    def last(self) -> str:
        return self.days[-1]["delivery_date"]

    def day(self, delivery_date: str) -> dict[str, Any] | None:
        """The same decoded fields as ``Ledger.day``."""
        i = self._position.get(delivery_date)
        if i is None:
            return None
        a = self._arrays
        n = int(a["n_hours"][i])
        start = datetime.fromtimestamp(int(a["start"][i]), timezone.utc)
        forecast = [{"utc": f"{start + timedelta(hours=h):%Y-%m-%dT%H:%MZ}", "hour_local": int(a["hour_local"][i, h]),
                     **{c: float(a["q"][i, h, j]) for j, c in enumerate(QCOLS)},
                     "p_negative": float(a["p_negative"][i, h])} for h in range(n)]
        schedules = {}
        for k, name in enumerate(PLANS):
            c, d = a["charge"][i, k, :n], a["discharge"][i, k, :n]
            schedules[f"schedule_{name}"] = {"charge": c, "discharge": d, "soc": simulate_soc(c, d, CFG.battery)}
        return {**self.days[i], **schedules, "forecast": forecast, "actual": a["y"][i, :n].tolist(),
                "scenarios": a["scenarios"][i, :, :n].astype(float), "battery": DEFAULT_BATTERY,
                "model_version": self.info["model_version"], "locked_at": None, "graded_at": None,
                "payload_sha256": None}

    @cached_property
    def tou_profile(self) -> np.ndarray:
        return np.array(self.info["tou_profile"])


@lru_cache(maxsize=1)
def backtest() -> Backtest:
    return Backtest()


def battery_of(params: dict[str, float]) -> Battery:
    return Battery(**{f: params[f] for f in BATTERY_FIELDS})


def plan_view(plan: Schedule, bat: Battery, scenarios: np.ndarray, actual: np.ndarray | None) -> dict[str, Any]:
    """A schedule in chart units, its scenario outlook, and its realised result once prices are known."""
    net = plan.discharge - plan.charge
    wear = bat.degradation_eur_per_mwh * float(plan.charge.sum() + plan.discharge.sum())
    outcomes = np.sort(scenarios @ net - wear)
    k = max(1, round(0.1 * len(outcomes)))
    out: dict[str, Any] = {
        "charge": plan.charge.round(3).tolist(), "discharge": plan.discharge.round(3).tolist(),
        "soc_pct": (100 * plan.soc / bat.energy_mwh).round(2).tolist(),
        "expected_pnl": round(float(outcomes.mean()), 2), "bad_case_pnl": round(float(outcomes[:k].mean()), 2),
        "cycles": round(settle(plan, np.zeros(len(net)), bat).cycles, 3), "pnl": None}
    if actual is not None:
        out["pnl"] = round(settle(plan, actual, bat).pnl_eur, 2)
    return out


def _schedule(raw: dict[str, Any]) -> Schedule:
    return Schedule(*(np.asarray(raw[k], dtype=float) for k in ("charge", "discharge", "soc")))


def stored_plans(row: dict[str, Any]) -> dict[str, Schedule]:
    return {p: _schedule(row[f"schedule_{p}"]) for p in PLANS if row.get(f"schedule_{p}")}


def plan_views(row: dict[str, Any], plans: dict[str, Schedule], bat: Battery) -> dict[str, dict[str, Any]]:
    scenarios = np.asarray(row["scenarios"], dtype=float)
    actual = np.asarray(row["actual"], dtype=float) if row.get("actual") else None
    return {name: plan_view(plan, bat, scenarios, actual) for name, plan in plans.items()}


def day_view(row: dict[str, Any], live: bool) -> dict[str, Any]:
    """JSON for one delivery day. ``status``: locked, graded or backtest."""
    actual = row.get("actual")
    hours = [{**{k: round(v, 2) if isinstance(v, float) and k != "p_negative" else v for k, v in h.items()},
              "p_negative": round(h["p_negative"], 4), "label": hour_label(h["utc"]),
              "actual": round(actual[i], 2) if actual else None} for i, h in enumerate(row["forecast"])]
    status = "backtest" if not live else "graded" if row["graded_at"] else "locked"
    return {"delivery_date": row["delivery_date"], "status": status, "model_version": row["model_version"],
            "locked_at": row["locked_at"], "graded_at": row["graded_at"], "sha256": row["payload_sha256"],
            "hash_ok": row.get("hash_ok"), "battery": row["battery"], "hours": hours,
            "metrics": {m: row[m] for m in DAY_METRICS} if actual else None,
            "plans": plan_views(row, stored_plans(row), battery_of(row["battery"]))}


def hour_label(utc: str) -> str:
    return datetime.fromisoformat(utc.replace("Z", "+00:00")).astimezone(PARIS).strftime("%H:%M")


def expected_hours(delivery_date: str) -> int:
    return len(day_hours(date.fromisoformat(delivery_date)))
