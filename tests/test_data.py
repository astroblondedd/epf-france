import numpy as np
import pandas as pd
import pytest

from src.data.build import build_hourly, hourly_mean, hourly_price
from src.data.energy_charts import parse_series
from src.data.http import cached_fetch, year_chunks
from src.data.odre import parse_csv
from src.data.timeutils import add_delivery_columns, hourly_index, hours_in_day
from src.features.panel import daily_matrix


@pytest.mark.parametrize("day,n", [("2024-03-31", 23), ("2024-10-27", 25), ("2025-03-30", 23),
                                   ("2025-10-26", 25), ("2026-03-29", 23), ("2024-06-01", 24)])
def test_hours_in_day(day, n):
    assert hours_in_day(day) == n
    idx = hourly_index(day, day)
    assert len(idx) == n and idx.is_unique
    d = add_delivery_columns(pd.DataFrame(index=idx))
    assert (d["delivery_date"] == pd.Timestamp(day)).all()
    assert d["hour_idx"].tolist() == list(range(n))
    assert d["hour_local"].iloc[0] == 0 and d["hour_local"].iloc[-1] == 23


def test_dst_local_hours():
    spring = add_delivery_columns(pd.DataFrame(index=hourly_index("2024-03-31", "2024-03-31")))
    autumn = add_delivery_columns(pd.DataFrame(index=hourly_index("2024-10-27", "2024-10-27")))
    assert 2 not in spring["hour_local"].tolist()
    assert (autumn["hour_local"] == 2).sum() == 2


def test_daily_matrix_dst_convention():
    df = add_delivery_columns(pd.DataFrame(index=hourly_index("2024-10-26", "2024-10-28")))
    df["v"] = np.arange(len(df), dtype=float)
    m = daily_matrix(df, "v", pd.date_range("2024-10-26", "2024-10-28"))
    dup = df[(df["delivery_date"] == "2024-10-27") & (df["hour_local"] == 2)]["v"]
    assert m.loc["2024-10-27", 2] == dup.mean()
    df = add_delivery_columns(pd.DataFrame(index=hourly_index("2024-03-30", "2024-04-01")))
    df["v"] = np.arange(len(df), dtype=float)
    m = daily_matrix(df, "v", pd.date_range("2024-03-30", "2024-04-01"))
    assert m.loc["2024-03-31", 2] == 0.5 * (m.loc["2024-03-31", 1] + m.loc["2024-03-31", 3])
    assert m.notna().all().all()


def test_mtu_transition_exact_mean():
    """Hourly products until 30 Sep 2025, quarter-hours from delivery day 1 Oct 2025 (22:00 UTC)."""
    rng = np.random.default_rng(0)
    cut = pd.Timestamp("2025-09-30 22:00", tz="UTC")
    before = pd.date_range(cut - pd.Timedelta(days=1), cut, freq="h", inclusive="left")
    after = pd.date_range(cut, cut + pd.Timedelta(days=1), freq="15min", inclusive="left")
    s = pd.concat([pd.Series(rng.normal(50, 30, len(before)), before), pd.Series(rng.normal(50, 30, 96), after)])
    out = hourly_price(s)
    assert len(out) == 48 and out["price"].notna().all()
    assert (out["n_obs"].iloc[:24] == 1).all() and (out["n_obs"].iloc[24:] == 4).all()
    np.testing.assert_array_equal(out["price"].iloc[:24], s.iloc[:24])
    np.testing.assert_allclose(out["price"].iloc[24:], s.iloc[24:].to_numpy().reshape(24, 4).mean(axis=1), rtol=0, atol=1e-12)


def test_incomplete_quarter_hours_are_not_averaged():
    idx = pd.date_range("2025-11-01", periods=16, freq="15min", tz="UTC")
    s = pd.Series(10.0, idx)
    assert np.isnan(hourly_price(s.drop(idx[5]))["price"].iloc[1])
    # a lone :00 quarter between complete hours is not a 60-minute product
    assert np.isnan(hourly_price(s.drop(idx[5:8]))["price"].iloc[1])


def test_quarter_hours_on_25h_day():
    s = pd.Series(1.0, pd.date_range("2025-10-25 22:00", "2025-10-26 23:00", freq="15min", inclusive="left", tz="UTC"))
    assert len(hourly_price(s)) == 25


def test_missing_hours_stay_visible():
    idx = hourly_index("2024-01-01", "2024-01-02")
    price = pd.Series(1.0, idx).drop(idx[5])
    grid = pd.DataFrame({c: 1.0 for c in ["load", "nuclear", "wind", "solar", "hydro", "gas", "pumping", "co2", "load_fc_j1"]}, idx)
    grid["source"] = "cons-def"
    h = build_hourly({"price_fr": price}, grid, {}, pd.DataFrame(index=idx), "2024-01-01", "2024-01-02")
    assert len(h) == 48 and h["price_fr"].isna().sum() == 1 and h["price_fr"].isna().iloc[5]


def test_parse_energy_charts():
    s = parse_series({"unix_seconds": [1704063600, 1704067200], "price": [1.5, None]}, "price")
    assert s.index[0] == pd.Timestamp("2023-12-31 23:00", tz="UTC")
    assert s.iloc[0] == 1.5 and np.isnan(s.iloc[1])


def test_parse_eco2mix_half_hours():
    raw = ("date_heure;nature;consommation;prevision_j1;nucleaire;eolien;solaire;hydraulique;gaz;pompage;taux_co2\n"
           "2024-01-01T00:00:00+00:00;Def;100;90;1;1;1;1;1;-1;20\n2024-01-01T00:15:00+00:00;Def;;94;;;;;;;\n"
           "2024-01-01T00:30:00+00:00;Def;200;98;3;1;1;1;1;-1;30\n").encode()
    h = hourly_mean(parse_csv(raw)[["load", "load_fc_j1", "co2"]])
    assert h.iloc[0].tolist() == [150, 94, 25]


def test_year_chunks():
    assert year_chunks("2022-01-01", "2023-03-02") == [("2022-01-01", "2022-12-31"), ("2023-01-01", "2023-03-02")]


def test_cache_reuse_refresh_and_no_content(tmp_path):
    class Fake:
        calls = 0

        def get(self, url, params):
            self.calls += 1
            return b"{}"

    c, f = Fake(), tmp_path / "x.json"
    recent = pd.Timestamp.now().strftime("%Y-%m-%d")
    cached_fetch(c, "u", {}, f, recent, refresh=False)
    cached_fetch(c, "u", {}, f, recent, refresh=False)
    assert c.calls == 1                       # cached
    cached_fetch(c, "u", {}, f, recent, refresh=True)
    assert c.calls == 2                       # --current re-fetches recent periods
    cached_fetch(c, "u", {}, tmp_path / "old.json", "2022-12-31", refresh=False)
    cached_fetch(c, "u", {}, tmp_path / "old.json", "2022-12-31", refresh=True)
    assert c.calls == 3                       # settled periods are kept
    assert parse_series({}, "price").empty    # an uncovered period parses to an empty series
