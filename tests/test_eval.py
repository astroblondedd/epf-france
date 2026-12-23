import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.eval import leakage
from src.eval.metrics import dispatch_metrics, f1, forecast_metrics, pinball, winkler
from src.features import panel as panel_mod
from src.optimization import backtest


def test_pinball_and_winkler_by_hand():
    q = np.array([[0.0, 5, 10, 15, 20]])
    np.testing.assert_allclose(pinball(np.array([12.0]), q)[0], [1.2, 1.75, 1.0, 0.75, 0.8])
    y = np.array([-5.0, 10.0, 26.0])
    np.testing.assert_allclose(winkler(y, np.zeros(3), np.full(3, 20.0)), [70, 20, 80])
    assert f1(np.array([True, True, False]), np.array([True, False, True])) == pytest.approx(0.5)


def test_median_minimises_pinball():
    y = np.random.default_rng(0).exponential(1, 4001)
    grid = np.linspace(0, 3, 301)
    loss = [pinball(y, np.full((len(y), 5), g))[:, 4].mean() for g in grid]
    assert grid[int(np.argmin(loss))] == pytest.approx(np.quantile(y, 0.9), abs=0.02)


@pytest.fixture(scope="module")
def audit_result(hourly, small_cfg):
    return leakage.audit(hourly, small_cfg, ["2025-10-01", "2025-10-26"], warmup_days=35)


def test_perturbation_audit_passes(audit_result):
    assert set(audit_result["artefact"]) >= {"features", "forecast: lgbm_cqr", "schedule: stochastic_cvar"}
    assert (audit_result["max_change_until_T"] == 0).all()
    assert leakage.passed(audit_result)


def test_perturbation_audit_passes_with_the_day_ahead_load_forecast(hourly, small_cfg):
    cfg = dataclasses.replace(small_cfg, feature_set="j1load")
    assert leakage.passed(leakage.audit(hourly, cfg, ["2025-10-15"], warmup_days=35))


def test_audit_catches_a_planted_leak(hourly, small_cfg, monkeypatch):
    honest = panel_mod.build_panel

    def leaky(h, cfg=small_cfg, last_day=None):
        p = honest(h, cfg, last_day)
        return p.assign(p_leak=p["y"])  # same-day price

    monkeypatch.setattr(leakage, "build_panel", leaky)
    res = leakage.audit(hourly, small_cfg, ["2025-10-15"], warmup_days=35).set_index("artefact")
    assert not leakage.passed(res.reset_index())
    assert res.loc["features", "max_change_until_T"] > 0
    assert res.loc["forecast: lgbm", "max_change_until_T"] > 0


def test_backtest_uses_actual_prices_and_reconciles(hourly, small_cfg):
    cfg = dataclasses.replace(small_cfg, test_start="2025-10-01")
    from src.models import walkforward
    fc = walkforward.run(panel_mod.build_panel(hourly, cfg), cfg, "2025-08-20")[0]["lgbm_cqr"]
    daily, sched = backtest.run(hourly, fc, cfg)
    bat = cfg.battery
    x = sched.join(hourly["price_fr"])
    x["pnl"] = x["price_fr"] * (x["discharge"] - x["charge"]) - bat.degradation_eur_per_mwh * (x["discharge"] + x["charge"])
    rebuilt = x.groupby(["strategy", "delivery_date"])["pnl"].sum()
    stored = daily.set_index(["strategy", "delivery_date"])["pnl_eur"]
    pd.testing.assert_series_equal(rebuilt.sort_index(), stored.sort_index(), check_names=False)
    m = dispatch_metrics(daily, bat).set_index("strategy")
    assert m.loc["oracle", "pct_of_oracle"] == pytest.approx(100)
    assert (m["total_pnl_eur"] <= m.loc["oracle", "total_pnl_eur"] + 1e-6).all()
    assert (sched[sched["delivery_date"] == "2025-10-26"].groupby("strategy").size() == 25).all()


def test_forecast_metrics_perfect_forecast():
    idx = pd.date_range("2024-01-01", periods=100, freq="h", tz="UTC")
    y = np.linspace(-20, 100, 100)
    df = pd.DataFrame({"y": y, **{c: y for c in ("q10", "q25", "q50", "q75", "q90")}}, idx)
    from src.config import CFG
    m = forecast_metrics(df, CFG)
    assert m["mae"] == 0 and m["mean_pinball"] == 0 and m["neg_price_f1"] == 1 and m["top5pct_spike_capture"] == 1
