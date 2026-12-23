"""The hand-built HiGHS programs must agree with the CVXPY ones used by the backtest."""
import dataclasses

import numpy as np
import pytest

from app.api.replay import backtest
from app.api.solver import dispatch
from src.config import CFG
from src.optimization.battery import DispatchProgram, Dispatcher
from src.optimization.settlement import settle
from tests.test_optimization import check_feasible

BATTERIES = [CFG.battery, dataclasses.replace(CFG.battery, power_mw=40, energy_mwh=35, round_trip_eff=0.75,
                                              degradation_eur_per_mwh=0.0)]


@pytest.mark.parametrize("bat", BATTERIES)
@pytest.mark.parametrize("n, lam", [(23, 0.0), (24, 0.1), (25, 2.0)])
def test_same_optimum_as_cvxpy(bat, n, lam):
    rng = np.random.default_rng(n)
    scen = 40 + 60 * np.sin(np.arange(n) / 3) + rng.normal(0, 30, (50, n))
    schedule, value = dispatch(scen.mean(0), bat, scen, lam)
    reference = Dispatcher(bat, 50, lam)
    reference.solve(scen.mean(0), scen)
    program = list(reference._cache.values())[-1]
    assert value == pytest.approx(program.problem.value, abs=1e-5)
    check_feasible(schedule, bat)


def test_binary_fallback_at_deeply_negative_prices():
    price = np.full(24, -300.0)
    schedule, value = dispatch(price, CFG.battery)
    check_feasible(schedule)
    exact = DispatchProgram(24, CFG.battery, exclusive=True)
    exact.solve(price)
    assert value == pytest.approx(exact.problem.value, rel=1e-6)


@pytest.mark.parametrize("day", ["2024-03-31", "2025-01-20", "2026-05-01", "2026-10-25"])
def test_reproduces_backtest_pnl_on_real_days(day):
    row = backtest().day(day)
    actual, scen = np.array(row["actual"]), row["scenarios"]
    cvar = dispatch(scen.mean(0), CFG.battery, scen, CFG.risk_lambda, CFG.cvar_alpha)[0]
    oracle = dispatch(actual, CFG.battery)[0]
    assert settle(cvar, actual, CFG.battery).pnl_eur == pytest.approx(row["pnl_cvar"], abs=0.05)
    assert settle(oracle, actual, CFG.battery).pnl_eur == pytest.approx(row["pnl_oracle"], abs=0.05)
