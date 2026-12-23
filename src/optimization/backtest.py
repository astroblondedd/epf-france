"""Out-of-sample dispatch backtest of the four strategies."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import Config
from src.models.scenarios import ScenarioGenerator
from src.optimization.battery import Dispatcher, Schedule, settle

log = logging.getLogger(__name__)
STRATEGIES = ("naive_tou", "deterministic_lp", "stochastic_cvar", "oracle")


def tou_profile(hourly: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Mean price by local hour over the calendar year before the test window (never the test data)."""
    end = pd.Timestamp(cfg.test_start)
    d = hourly["delivery_date"]
    h = hourly[(d >= end - pd.DateOffset(years=1)) & (d < end)]
    if h.empty:
        raise ValueError("no history before the test window for the time-of-use rule")
    return h.groupby("hour_local")["price_fr"].mean().reindex(range(24)).to_numpy()


def co2_avoided_t(s: Schedule, co2: np.ndarray) -> float:
    """Tonnes avoided, valuing each MWh at the grid's average intensity (g/kWh = kg/MWh)."""
    return float(np.nansum((s.discharge - s.charge) * co2) / 1000.0)


def run(hourly: pd.DataFrame, fc: pd.DataFrame, cfg: Config, start: str | None = None,
        end: str | None = None, strategies: tuple[str, ...] = STRATEGIES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (daily results, hourly schedules). Schedules use forecasts only; PnL uses actual prices.

    A day whose schedule is needed but whose actual prices are incomplete keeps its schedule and gets
    a NaN PnL, and is excluded from every strategy alike by the reports.
    """
    start = pd.Timestamp(start or cfg.test_start)
    end = pd.Timestamp(end) if end else fc["delivery_date"].max()
    bat = cfg.battery
    gen = ScenarioGenerator(fc, cfg)
    profile = tou_profile(hourly, cfg) if "naive_tou" in strategies else None
    lp = Dispatcher(bat)
    cvar = Dispatcher(bat, cfg.n_scenarios, cfg.risk_lambda, cfg.cvar_alpha)
    window = fc[(fc["delivery_date"] >= start) & (fc["delivery_date"] <= end)]
    co2_all = hourly["co2"].interpolate(limit=6, limit_area="inside")
    daily, sched = [], []
    for day, g in window.groupby("delivery_date"):
        actual = hourly["price_fr"].reindex(g.index).to_numpy()
        co2 = co2_all.reindex(g.index).to_numpy()
        plans: dict[str, Schedule] = {}
        for name in strategies:
            if name == "naive_tou":
                plans[name] = lp.solve(profile[g["hour_local"].to_numpy()])
            elif name == "deterministic_lp":
                plans[name] = lp.solve(g["q50"].to_numpy())
            elif name == "stochastic_cvar":
                scen = gen.sample(day)
                plans[name] = cvar.solve(scen.mean(axis=0), scen)
            elif name == "oracle":
                if np.isfinite(actual).all():
                    plans[name] = lp.solve(actual)
        for name, s in plans.items():
            r = settle(s, actual, bat)
            daily.append({"delivery_date": day, "strategy": name, "pnl_eur": r.pnl_eur,
                          "energy_eur": r.energy_eur, "degradation_eur": r.degradation_eur,
                          "throughput_mwh": r.throughput_mwh, "cycles": r.cycles,
                          "co2_avoided_t": co2_avoided_t(s, co2)})
            sched.append(pd.DataFrame({"delivery_date": day, "strategy": name, "charge": s.charge,
                                       "discharge": s.discharge, "soc_end": s.soc[1:]}, index=g.index))
    log.info("dispatch: %d days, MILP fallback used %d times", window["delivery_date"].nunique(),
             lp.milp_calls + cvar.milp_calls)
    return pd.DataFrame(daily), pd.concat(sched)
