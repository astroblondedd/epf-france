import numpy as np
import pandas as pd
import pytest

from src.features.panel import build_panel, causal_loc_scale, feature_columns


def test_one_row_per_real_hour(hourly, small_cfg):
    p = build_panel(hourly, small_cfg)
    assert p.index.equals(hourly.index)
    assert (p["delivery_date"] == "2025-10-26").sum() == 25


def test_lags_point_to_the_right_day(hourly, small_cfg):
    p = build_panel(hourly, small_cfg)
    row = p[(p["delivery_date"] == "2025-09-10") & (p["hour_local"] == 18)].iloc[0]

    def actual(day, col):
        return hourly[(hourly["delivery_date"] == day) & (hourly["hour_local"] == 18)][col].iloc[0]

    for lag, day in ((1, "2025-09-09"), (2, "2025-09-08"), (7, "2025-09-03")):
        assert row["loc"] + row["scale"] * np.sinh(row[f"p_d{lag}_h"]) == pytest.approx(actual(day, "price_fr"))
    assert row["g_load_d2_h"] == pytest.approx(actual("2025-09-08", "load") / 1e3)
    assert row["f1_load_h"] == pytest.approx(actual("2025-09-09", "fc_load") / 1e3)
    assert row["sp_de_lu_h"] == pytest.approx(np.arcsinh(
        (actual("2025-09-09", "price_fr") - actual("2025-09-09", "price_de_lu")) / row["scale"]))


def test_scale_excludes_the_delivery_day():
    P = pd.DataFrame(np.random.default_rng(0).normal(50, 10, (60, 24)), pd.date_range("2024-01-01", periods=60))
    Q = P.copy()
    Q.iloc[40:] += 1000
    a, b = causal_loc_scale(P), causal_loc_scale(Q)
    pd.testing.assert_frame_equal(a.iloc[:41], b.iloc[:41])
    assert a["loc"].iloc[41] != b["loc"].iloc[41]


def test_holidays_and_undeclared_features(hourly, small_cfg):
    p = build_panel(hourly, small_cfg)
    assert (p.loc[p["delivery_date"] == "2025-07-14", "cal_holiday"] == 1).all()
    assert (p.loc[p["delivery_date"] == "2025-07-15", "cal_holiday"] == 0).all()
    with pytest.raises(ValueError, match="availability"):
        feature_columns(p.assign(mystery=1.0))


def test_live_row_for_an_unpriced_day(hourly, small_cfg):
    nxt = hourly["delivery_date"].max() + pd.Timedelta(days=1)
    p = build_panel(hourly, small_cfg, last_day=nxt)
    live = p[p["delivery_date"] == nxt]
    assert len(live) == 24 and live["y"].isna().all() and live["p_d1_h"].notna().all()
