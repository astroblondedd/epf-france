"""Turn native-resolution raw series into the canonical hourly table."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import CFG, PROCESSED_DIR, Config
from src.data import energy_charts, odre
from src.data.timeutils import add_delivery_columns, hourly_index

log = logging.getLogger(__name__)
GRID_COLS = ["load", "nuclear", "wind", "solar", "hydro", "gas", "pumping", "co2"]
FC_COLS = ["load_fc_j1", "fc_load", "fc_solar", "fc_wind_on", "fc_wind_off"]
EC_COLS = ["ec_nuclear", "ec_load", "ec_solar", "ec_wind_on"]


def hourly_price(s: pd.Series) -> pd.DataFrame:
    """Exact arithmetic hourly mean of a price series at 60-min or 15-min resolution.

    Returns ``price`` and ``n_obs``. An hour is valid with one native hourly price (stamped :00) or
    with all four quarter-hours; anything else (1-3 quarters inside a 15-min regime) is set to NaN
    rather than averaged from an incomplete set.
    """
    s = s.dropna()
    hour = s.index.floor("h")
    g = s.groupby(hour)
    out = pd.DataFrame({"price": g.mean(), "n_obs": g.size()})
    on_hour = pd.Series(s.index == hour, index=s.index).groupby(hour).all()
    # A lone :00 value next to a 4-quarter hour is an incomplete 15-min hour, not a 60-min product.
    n = out["n_obs"].reindex(pd.date_range(out.index.min(), out.index.max(), freq="h"))
    quarter_nearby = ((n.shift(1) == 4) & (n.shift(-1) == 4)).reindex(out.index)
    ok = (out["n_obs"] == 4) | ((out["n_obs"] == 1) & on_hour & ~quarter_nearby)
    out.loc[~ok, "price"] = np.nan
    out.index.name = "utc"
    return out


def hourly_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Mean of the non-null sub-hourly power/intensity readings of each UTC hour."""
    out = df.groupby(df.index.floor("h")).mean(numeric_only=True)
    out.index.name = "utc"
    return out


def build_hourly(prices: dict[str, pd.Series], grid: pd.DataFrame, forecasts: dict[str, pd.Series],
                 power: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    idx = hourly_index(start, end)
    out = pd.DataFrame(index=idx)
    for col, s in prices.items():
        h = hourly_price(s)
        out[col] = h["price"].reindex(idx)
        if col == "price_fr":
            out["n_obs_fr"] = h["n_obs"].reindex(idx)
    g = hourly_mean(grid[GRID_COLS + ["load_fc_j1"]])
    for c in g.columns:
        out[c] = g[c].reindex(idx)
    out["grid_source"] = grid["source"].groupby(grid.index.floor("h")).first().reindex(idx)
    for col, s in forecasts.items():
        out[col] = hourly_mean(s.to_frame(col))[col].reindex(idx) if len(s) else np.nan
    p = hourly_mean(power)
    for c in EC_COLS:
        out[c] = p[c].reindex(idx) if c in p else np.nan
    return add_delivery_columns(out)


def last_complete_day() -> str:
    today = pd.Timestamp.now(tz="Europe/Paris").tz_localize(None).normalize()
    return (today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def load_or_build(end: str | None = None, refresh: bool = False, cfg: Config = CFG) -> tuple[pd.DataFrame, dict]:
    """Fetch (or reuse the raw cache) and write ``data/processed/hourly.parquet``."""
    end = end or last_complete_day()
    log.info("fetching %s..%s (refresh=%s)", cfg.data_start, end, refresh)
    prices, power, forecasts = energy_charts.fetch_all(cfg.data_start, end, refresh)
    grid = odre.fetch_eco2mix(cfg.data_start, end, refresh)
    hourly = build_hourly(prices, grid, forecasts, power, cfg.data_start, end)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(PROCESSED_DIR / "hourly.parquet")
    native = {"prices": prices, "grid": grid, "forecasts": forecasts}
    return hourly, native
