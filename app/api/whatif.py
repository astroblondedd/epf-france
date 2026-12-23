"""Re-solve one day's dispatch for another battery or another risk weight."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from app.api.replay import DEFAULT_BATTERY, backtest, battery_of, plan_views, stored_plans
from app.api.solver import dispatch
from src.config import CFG


class WhatIf(BaseModel):
    """Ranges match the sliders. State-of-charge limits (10%, 90%, start and end at 50%) stay fixed."""

    delivery_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    power_mw: float = Field(CFG.battery.power_mw, ge=1, le=100, allow_inf_nan=False)
    energy_mwh: float = Field(CFG.battery.energy_mwh, ge=1, le=400, allow_inf_nan=False)
    round_trip_eff: float = Field(CFG.battery.round_trip_eff, ge=0.6, le=1.0, allow_inf_nan=False)
    degradation_eur_per_mwh: float = Field(CFG.battery.degradation_eur_per_mwh, ge=0, le=50, allow_inf_nan=False)
    risk_lambda: float = Field(CFG.risk_lambda, ge=0, le=5, allow_inf_nan=False)

    def params(self) -> dict[str, float]:
        return {**DEFAULT_BATTERY, **self.model_dump(exclude={"delivery_date"})}


def solve(row: dict[str, Any], request: WhatIf) -> dict[str, Any]:
    """Schedules for the requested battery, next to the stored ones, with the difference in EUR."""
    params, stored = request.params(), row["battery"]
    before = plan_views(row, stored_plans(row), battery_of(stored))
    if all(math.isclose(params[k], stored[k]) for k in params):
        after = before     # the same problem: show the stored schedules, not another optimum of equal value
    else:
        bat = battery_of(params)
        scenarios = np.asarray(row["scenarios"], dtype=float)
        median = np.array([h["q50"] for h in row["forecast"]])
        profile = backtest().tou_profile[[h["hour_local"] for h in row["forecast"]]]
        plans = {"lp": dispatch(median, bat)[0],
                 "cvar": dispatch(scenarios.mean(axis=0), bat, scenarios, params["risk_lambda"], params["cvar_alpha"])[0],
                 "tou": dispatch(profile, bat)[0]}
        if row.get("actual"):
            plans["oracle"] = dispatch(np.asarray(row["actual"]), bat)[0]
        after = plan_views(row, plans, bat)
    return {"delivery_date": row["delivery_date"], "battery": params, "baseline_battery": stored, "plans": after,
            "baseline": {k: {m: v[m] for m in ("pnl", "expected_pnl", "bad_case_pnl", "cycles")}
                         for k, v in before.items()}}
