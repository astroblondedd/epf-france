import numpy as np
import pytest

from src.config import Battery
from src.optimization.battery import DispatchProgram, Dispatcher, Schedule, settle, simulate_soc

BAT = Battery()


def check_feasible(s, bat=BAT):
    tol = 1e-6
    assert s.charge.min() >= -tol and s.discharge.min() >= -tol
    assert (s.charge + s.discharge).max() <= bat.power_mw + tol
    assert s.soc.min() >= bat.soc_min_frac * bat.energy_mwh - tol
    assert s.soc.max() <= bat.soc_max_frac * bat.energy_mwh + tol
    assert s.soc[-1] == pytest.approx(s.soc[0], abs=1e-6)
    assert np.minimum(s.charge, s.discharge).max() < 1e-6
    # energy conservation: over a closed cycle, energy out = round-trip efficiency * energy in
    assert s.discharge.sum() == pytest.approx(bat.round_trip_eff * s.charge.sum(), abs=1e-6)


@pytest.mark.parametrize("n", [23, 24, 25])
def test_lp_and_cvar_feasible(n):
    rng = np.random.default_rng(n)
    scen = 60 + 40 * np.sin(np.arange(n) / 3) + rng.normal(0, 25, (50, n))
    check_feasible(Dispatcher(BAT).solve(scen.mean(0)))
    check_feasible(Dispatcher(BAT, 50, 0.3).solve(scen.mean(0), scen))


def test_flat_prices_mean_no_trading():
    s = Dispatcher(BAT).solve(np.full(24, 50.0))
    assert s.charge.sum() + s.discharge.sum() == pytest.approx(0, abs=1e-8)


def test_known_two_level_optimum():
    """Free at 00-11h, 100 EUR at 12-23h: buy 8 MWh of SoC, sell it, exactly computable."""
    p = np.r_[np.zeros(12), np.full(12, 100.0)]
    r = settle(Dispatcher(BAT).solve(p), p, BAT)
    sold, bought = 8 * BAT.eta, 8 / BAT.eta
    assert r.pnl_eur == pytest.approx(100 * sold - 5 * (sold + bought), abs=1e-4)


def test_pnl_accounting_by_hand():
    c, d = np.array([10.0, 0, 0]), np.array([0, 0, 8.8])
    r = settle(Schedule(c, d, simulate_soc(c, d, BAT)), np.array([-20.0, 50.0, 120.0]), BAT)
    assert r.energy_eur == pytest.approx(10 * 20 + 8.8 * 120)
    assert r.degradation_eur == pytest.approx(5 * 18.8)
    assert r.pnl_eur == pytest.approx(200 + 1056 - 94)
    assert simulate_soc(c, d, BAT)[-1] == pytest.approx(10.0)


def test_no_simultaneous_flows_at_deeply_negative_prices():
    p = np.full(24, -300.0)
    lp = DispatchProgram(24, BAT).solve(p)
    assert np.minimum(lp.charge, lp.discharge).max() > 1  # the relaxation does burn energy here
    disp = Dispatcher(BAT)
    check_feasible(disp.solve(p))
    assert disp.milp_calls == 1


def test_oracle_dominates():
    rng = np.random.default_rng(3)
    for _ in range(10):
        actual = 50 + rng.normal(0, 40, 24)
        guess = actual + rng.normal(0, 30, 24)
        disp = Dispatcher(BAT)
        assert settle(disp.solve(actual), actual, BAT).pnl_eur >= settle(disp.solve(guess), actual, BAT).pnl_eur - 1e-6


def test_cvar_lp_matches_direct_cvar_and_reduces_tail_loss():
    rng = np.random.default_rng(5)
    scen = 60 + 35 * np.sin(np.arange(24) / 3.5) + 40 * rng.standard_normal((50, 1)) * np.linspace(-1, 1, 24) \
        + rng.normal(0, 15, (50, 24))
    lam, alpha = 2.0, 0.9  # (1 - alpha) * 50 = 5 whole scenarios, so CVaR is a plain average
    prog = DispatchProgram(24, BAT, 50, lam, alpha)
    s = prog.solve(scen.mean(0), scen)

    def stats(x):
        pnl = scen @ (x.discharge - x.charge) - 5 * (x.discharge + x.charge).sum()
        return pnl.mean(), np.sort(-pnl)[-5:].mean()

    mean, cvar = stats(s)
    assert prog.problem.value == pytest.approx(mean - lam * cvar, abs=1e-4)
    mean0, cvar0 = stats(Dispatcher(BAT).solve(scen.mean(0)))
    assert cvar <= cvar0 + 1e-6 and mean <= mean0 + 1e-6
    assert mean - lam * cvar >= mean0 - lam * cvar0 - 1e-6


def test_zero_risk_weight_is_the_mean_price_lp():
    rng = np.random.default_rng(8)
    scen = 60 + 30 * np.sin(np.arange(24) / 3) + rng.normal(0, 20, (50, 24))
    a = Dispatcher(BAT, 50, 0.0).solve(scen.mean(0), scen)
    b = Dispatcher(BAT).solve(scen.mean(0))
    np.testing.assert_allclose(a.discharge - a.charge, b.discharge - b.charge, atol=1e-7)
