import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.config import QCOLS, QUANTILES
from src.features.panel import build_panel
from src.models import walkforward
from src.models.common import make_blocks, train_slice
from src.models.conformal import conformalize
from src.models.scenarios import ScenarioGenerator, prob_below, quantile_function


@pytest.fixture(scope="module")
def results(hourly, small_cfg):
    panel = build_panel(hourly, small_cfg)
    return walkforward.run(panel, small_cfg)[0]


def test_same_hours_no_crossing(results):
    idx = results["lgbm_cqr"].index
    for name, df in results.items():
        assert df.index.equals(idx), name
        ok = df.dropna(subset=list(QCOLS))
        assert (np.diff(ok[list(QCOLS)].to_numpy(), axis=1) >= 0).all(), name
    assert len(results["lgbm_cqr"].dropna(subset=["q50"])) == len(idx)


def test_dst_days_are_forecast_completely(results):
    for df in results.values():
        assert (df["delivery_date"] == "2025-10-26").sum() == 25


def test_training_rows_precede_the_block(hourly, small_cfg):
    panel = build_panel(hourly, small_cfg)
    for b in make_blocks("2025-09-01", "2025-10-20", 7):
        assert train_slice(panel, b, 60)["delivery_date"].max() == b.first - pd.Timedelta(days=1)


def _toy_base(n_days, noise_scale, width, seed=0):
    """Forecast whose intervals ignore the true noise level."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-05-31 22:00", periods=24 * n_days, freq="h", tz="UTC")
    local = idx.tz_convert("Europe/Paris")
    df = pd.DataFrame({"delivery_date": local.tz_localize(None).normalize(), "hour_local": local.hour,
                       "hour_idx": local.hour, "scale": 10.0}, index=idx)
    df["y"] = 50 + noise_scale(np.arange(n_days).repeat(24)) * rng.standard_normal(len(idx))
    for c, z in zip(QCOLS, (-1.2816, -0.6745, 0, 0.6745, 1.2816)):
        df[c] = 50 + z * width
    return df


def test_conformal_recovers_coverage_after_a_regime_shift(small_cfg):
    """Noise triples halfway. A faster adaptive step recovers nominal coverage sooner."""
    base = _toy_base(140, lambda d: np.where(d < 70, 5.0, 15.0), width=4.0)
    late = base["delivery_date"] >= base["delivery_date"].max() - pd.Timedelta(days=50)

    def coverage(df):
        d = df[late]
        return float(((d["y"] >= d["q10"]) & (d["y"] <= d["q90"])).mean())

    raw = coverage(base)
    cov = {g: coverage(conformalize(base, dataclasses.replace(small_cfg, aci_gamma=g))[0]) for g in (0.005, 0.02)}
    assert raw < 0.4
    assert 0.74 < cov[0.02] < 0.88
    assert 0.65 < cov[0.005] < cov[0.02]   # the tuned step is slower: better on average, late after a shock


def test_quantile_function_hits_knots_and_inverts():
    q = np.array([[10.0, 20, 30, 45, 70]])
    for u, v in zip(QUANTILES, q[0]):
        assert quantile_function(q, np.array([[u]]), 0.3, 0.3)[0, 0] == pytest.approx(v)
    u = np.linspace(0.005, 0.995, 200)[:, None]
    x = quantile_function(q, u, 0.35, 0.35)[:, 0]
    assert (np.diff(x) > 0).all()
    back = np.array([prob_below(q, v, 0.35)[0] for v in x])
    np.testing.assert_allclose(back, u[:, 0], atol=1e-6)


def test_scenarios_shape_marginals_and_correlation(results, small_cfg):
    fc = results["lgbm_cqr"]
    gen = ScenarioGenerator(fc, dataclasses.replace(small_cfg, n_scenarios=4000))
    day = pd.Timestamp("2025-10-26")
    s = gen.sample(day)
    q = fc[fc["delivery_date"] == day][list(QCOLS)].to_numpy()
    assert s.shape == (4000, 25)
    np.testing.assert_allclose((s <= q[:, 2]).mean(axis=0), 0.5, atol=0.02)
    np.testing.assert_allclose((s <= q[:, 0]).mean(axis=0), 0.1, atol=0.02)
    np.testing.assert_array_equal(gen.sample(day), s)  # reproducible
    C = gen.correlation(day)
    assert np.linalg.eigvalsh(C).min() > 0 and np.allclose(np.diag(C), 1)
