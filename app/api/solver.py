"""The battery programs of ``src.optimization.battery``, written directly for HiGHS.

CVXPY and SciPy are too heavy for a serverless function, so the what-if endpoint builds the same linear
programs by hand. ``tests/test_app_solver.py`` checks that both give the same optimum.

Variables: c (n), d (n), s (n+1), then for the CVaR program the threshold v (1) and shortfalls xi (S).
The MILP fallback adds n binaries that forbid charging and discharging in the same hour.
"""
from __future__ import annotations

import highspy
import numpy as np

from src.config import Battery
from src.optimization.settlement import Schedule, simulate_soc

INF = highspy.kHighsInf


def _solve(price: np.ndarray, bat: Battery, scenarios: np.ndarray | None, lam: float, alpha: float,
           exclusive: bool) -> tuple[Schedule, float]:
    n = len(price)
    risk = scenarios is not None and lam > 0
    k = len(scenarios) if risk else 0
    c, d, s = 0, n, 2 * n                     # first column of each block
    v, xi = 3 * n + 1, 3 * n + 2
    u = 3 * n + 1 + (1 + k if risk else 0)
    n_col = u + (n if exclusive else 0)
    wear, eta, power = bat.degradation_eur_per_mwh, bat.eta, bat.power_mw
    s0 = bat.soc_init_frac * bat.energy_mwh

    cost, lower, upper = np.zeros(n_col), np.zeros(n_col), np.full(n_col, INF)
    cost[c:c + n], cost[d:d + n] = price + wear, wear - price     # minimise the expected loss
    lower[s:s + n + 1] = bat.soc_min_frac * bat.energy_mwh
    upper[s:s + n + 1] = bat.soc_max_frac * bat.energy_mwh
    lower[[s, s + n]] = upper[[s, s + n]] = s0
    if risk:
        cost[v], lower[v] = lam, -INF
        cost[xi:xi + k] = lam / ((1 - alpha) * k)

    rows: list[tuple[np.ndarray, np.ndarray, float, float]] = []   # columns, values, lower, upper
    for t in range(n):
        rows.append((np.array([c + t, d + t, s + t, s + t + 1]), np.array([-eta, 1 / eta, -1.0, 1.0]), 0.0, 0.0))
        if exclusive:
            upper[u + t] = 1.0
            rows.append((np.array([c + t, u + t]), np.array([1.0, -power]), -INF, 0.0))
            rows.append((np.array([d + t, u + t]), np.array([1.0, power]), -INF, power))
        else:
            rows.append((np.array([c + t, d + t]), np.array([1.0, 1.0]), -INF, power))
    if risk:
        trade = np.arange(2 * n)
        for w, path in enumerate(scenarios):   # xi_w + v + pnl_w >= 0
            rows.append((np.r_[trade, v, xi + w], np.r_[-path - wear, path - wear, 1.0, 1.0], 0.0, INF))

    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n_col, len(rows)
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, lower, upper
    lp.row_lower_ = np.array([r[2] for r in rows])
    lp.row_upper_ = np.array([r[3] for r in rows])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.cumsum([0, *(len(r[0]) for r in rows)])
    lp.a_matrix_.index_ = np.concatenate([r[0] for r in rows])
    lp.a_matrix_.value_ = np.concatenate([r[1] for r in rows])
    if exclusive:
        lp.integrality_ = [highspy.HighsVarType.kContinuous] * u + [highspy.HighsVarType.kInteger] * n
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    solver.setOptionValue("time_limit", 10.0)
    solver.passModel(lp)
    solver.run()
    if solver.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"HiGHS stopped with status {solver.modelStatusToString(solver.getModelStatus())}")
    x = np.array(solver.getSolution().col_value)
    charge, discharge = np.clip(x[c:c + n], 0, power), np.clip(x[d:d + n], 0, power)
    return Schedule(charge, discharge, simulate_soc(charge, discharge, bat)), -solver.getInfo().objective_function_value


def dispatch(price: np.ndarray, bat: Battery, scenarios: np.ndarray | None = None, lam: float = 0.0,
             alpha: float = 0.95) -> tuple[Schedule, float]:
    """Optimal schedule and objective. Re-solved as a MILP only if the LP charges and discharges at once."""
    price = np.asarray(price, dtype=float)
    schedule, value = _solve(price, bat, scenarios, lam, alpha, exclusive=False)
    if np.minimum(schedule.charge, schedule.discharge).max() > 1e-6:
        schedule, value = _solve(price, bat, scenarios, lam, alpha, exclusive=True)
    return schedule, value
