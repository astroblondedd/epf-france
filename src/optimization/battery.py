"""Battery dispatch programs (CVXPY + HiGHS) and exact PnL settlement.

Decision variables per hour t: c_t, d_t >= 0 (AC-side charge / discharge, MWh over one hour).
SoC:  s_{t+1} = s_t + eta c_t - d_t / eta,  bounds 10%-90%, s_T = s_0,  c_t + d_t <= P * 1h.
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np

from src.config import Battery
from src.optimization.settlement import Schedule, Settlement, settle, simulate_soc

__all__ = ["DispatchProgram", "Dispatcher", "Schedule", "Settlement", "settle", "simulate_soc"]


class DispatchProgram:
    """Parametrised program for an n-hour day; built once per (n, scenarios) and re-solved.

    max  E[pnl] - lam * CVaR_alpha(-pnl)      (``n_scenarios`` = 0 or lam = 0: plain LP)
    """

    def __init__(self, n: int, bat: Battery, n_scenarios: int = 0, lam: float = 0.0,
                 alpha: float = 0.95, exclusive: bool = False):
        self.n, self.bat = n, bat
        self.c = cp.Variable(n, nonneg=True)
        self.d = cp.Variable(n, nonneg=True)
        self.s = cp.Variable(n + 1)
        self.mean_price = cp.Parameter(n)
        s0 = bat.soc_init_frac * bat.energy_mwh
        cons = [
            self.s[0] == s0,
            self.s[1:] == self.s[:-1] + bat.eta * self.c - self.d / bat.eta,
            self.s >= bat.soc_min_frac * bat.energy_mwh,
            self.s <= bat.soc_max_frac * bat.energy_mwh,
            self.s[n] == s0,
        ]
        if exclusive:
            u = cp.Variable(n, boolean=True)
            cons += [self.c <= bat.power_mw * u, self.d <= bat.power_mw * (1 - u)]
        else:
            cons += [self.c + self.d <= bat.power_mw]
        wear = bat.degradation_eur_per_mwh * cp.sum(self.c + self.d)
        net = self.d - self.c
        objective = self.mean_price @ net - wear
        self.scen: cp.Parameter | None = None
        if n_scenarios and lam > 0:
            self.scen = cp.Parameter((n_scenarios, n))
            var = cp.Variable()                          # Rockafellar-Uryasev threshold (VaR)
            xi = cp.Variable(n_scenarios, nonneg=True)   # shortfall beyond it
            cons.append(xi >= -(self.scen @ net - wear) - var)
            objective = objective - lam * (var + cp.sum(xi) / ((1 - alpha) * n_scenarios))
        self.problem = cp.Problem(cp.Maximize(objective), cons)

    def solve(self, price: np.ndarray, scenarios: np.ndarray | None = None) -> Schedule:
        self.mean_price.value = np.asarray(price, dtype=float)
        if self.scen is not None:
            if scenarios is None:
                raise ValueError("this program needs price scenarios")
            self.scen.value = np.asarray(scenarios, dtype=float)
        self.problem.solve(solver=cp.HIGHS)
        if self.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"dispatch program ended with status {self.problem.status}")
        c = np.clip(self.c.value, 0, self.bat.power_mw)
        d = np.clip(self.d.value, 0, self.bat.power_mw)
        return Schedule(c, d, simulate_soc(c, d, self.bat))


class Dispatcher:
    """Solve the LP relaxation; fall back to the MILP only when it charges and discharges at once.

    Simultaneous flows burn energy in the losses, which only pays at deeply negative prices
    (below about -78 EUR/MWh with these parameters, see docs/math_notes.md), so the MILP is rare.
    """

    def __init__(self, bat: Battery, n_scenarios: int = 0, lam: float = 0.0, alpha: float = 0.95):
        self.args = (bat, n_scenarios, lam, alpha)
        self._cache: dict[tuple[int, bool], DispatchProgram] = {}
        self.milp_calls = 0

    def _program(self, n: int, exclusive: bool) -> DispatchProgram:
        if (n, exclusive) not in self._cache:
            self._cache[n, exclusive] = DispatchProgram(n, *self.args, exclusive=exclusive)
        return self._cache[n, exclusive]

    def solve(self, price: np.ndarray, scenarios: np.ndarray | None = None) -> Schedule:
        s = self._program(len(price), False).solve(price, scenarios)
        if np.minimum(s.charge, s.discharge).max() > 1e-6:
            self.milp_calls += 1
            s = self._program(len(price), True).solve(price, scenarios)
        return s
