"""Causal feature panel.

One row per delivery hour of day D. Information cut-off: D-1 11:00 Europe/Paris.

Lag rules, applied by construction (each block only ever sees a shifted matrix):

* prices, any zone      : delivery days <= D-1 (D-1 prices were published on D-2 around 13:00)
* realised grid data    : delivery days <= D-2 (D-1 is still in progress at 11:00)
* archived DA forecasts : delivery days <= D-1 (the D-1 vintage was published by D-2 18:00)
* J-1 load forecast of D: only in feature set "j1load" (vintage caveat, see data_audit.md)
"""
from __future__ import annotations

import functools

import holidays
import numpy as np
import pandas as pd

from src.config import CFG, Config
from src.data.timeutils import hourly_index

HOURS = np.arange(24)
META = ["delivery_date", "hour_local", "hour_idx", "loc", "scale", "y"]

# feature-name prefix -> (source, latest delivery day used, when that value became public)
AVAILABILITY: dict[str, tuple[str, str, str]] = {
    "p_": ("FR day-ahead price", "D-1", "D-2 ~13:00"),
    "vol_": ("FR day-ahead price", "D-1", "D-2 ~13:00"),
    "lvl_": ("FR day-ahead price", "D-1", "D-2 ~13:00"),
    "sp_": ("DE-LU/BE/ES day-ahead price", "D-1", "D-2 ~13:00"),
    "g_": ("RTE eCO2mix realised", "D-2", "D-1 00:00 (real-time feed)"),
    "f1_": ("archived day-ahead forecast", "D-1", "D-2 18:00 at the latest"),
    "f0_": ("day-ahead load forecast for D", "D", "D-1 10:00 (Reg. 543/2013 art. 6; vintage not archived)"),
    "cal_": ("calendar", "D", "always known"),
}


def daily_matrix(hourly: pd.DataFrame, col: str, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Days x 24 local hours. The repeated autumn hour is averaged, the missing spring hour interpolated."""
    m = hourly.pivot_table(index="delivery_date", columns="hour_local", values=col,
                           aggfunc="mean", dropna=False, observed=False)
    m = m.reindex(index=days, columns=HOURS).astype(float)
    n = hourly.groupby("delivery_date").size().reindex(days)
    spring = n.index[n == 23]
    m.loc[spring, 2] = 0.5 * (m.loc[spring, 1] + m.loc[spring, 3])
    return m


def causal_loc_scale(price: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    """Median and 1.4826*MAD of the trailing window of prices ending on D-1."""
    v = price.to_numpy()
    w = cfg.scale_window_days
    loc = np.full(len(v), np.nan)
    scale = np.full(len(v), np.nan)
    for i in range(w, len(v)):
        block = v[i - w:i]
        block = block[np.isfinite(block)]
        if block.size >= 24 * w // 2:
            loc[i] = np.median(block)
            scale[i] = max(1.4826 * np.median(np.abs(block - loc[i])), cfg.scale_floor)
    return pd.DataFrame({"loc": loc, "scale": scale}, index=price.index)


@functools.lru_cache(maxsize=None)
def _fr_holidays(year: int) -> frozenset:
    return frozenset(holidays.France(years=year).keys())


def is_holiday(days: pd.DatetimeIndex) -> np.ndarray:
    return np.array([d.date() in _fr_holidays(d.year) for d in days], dtype=float)


def to_z(p: pd.DataFrame | np.ndarray, loc: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """asinh-standardised prices, row-wise by day."""
    return np.arcsinh((np.asarray(p, dtype=float) - loc[:, None]) / scale[:, None])


def build_panel(hourly: pd.DataFrame, cfg: Config = CFG, last_day: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Long panel (one row per real delivery hour, 23/24/25 per day) with META columns and features.

    ``last_day`` may lie one day after the last observed price day, for a live forecast.
    """
    first = hourly["delivery_date"].min()
    last = pd.Timestamp(last_day) if last_day is not None else hourly["delivery_date"].max()
    days = pd.date_range(first, last, freq="D")
    mats = functools.partial(daily_matrix, hourly, days=days)

    P = mats("price_fr")
    ls = causal_loc_scale(P, cfg)
    loc, scale = ls["loc"].to_numpy(), ls["scale"].to_numpy()

    by_hour: dict[str, np.ndarray] = {}   # days x 24: value depends on the target hour
    by_day: dict[str, np.ndarray] = {}    # days: same value for the whole delivery day

    # --- own prices -------------------------------------------------------------------------
    for lag in (1, 2, 3, 7):
        z = to_z(P.shift(lag), loc, scale)
        by_hour[f"p_d{lag}_h"] = z
        by_day[f"p_d{lag}_mean"] = z.mean(axis=1)
        if lag == 1:
            by_day["p_d1_min"] = z.min(axis=1)
            by_day["p_d1_max"] = z.max(axis=1)
            by_day["p_d1_std"] = z.std(axis=1)
            for h in HOURS:
                by_day[f"p_d1_H{h:02d}"] = z[:, h]
    P1 = P.shift(1)
    s2 = scale[:, None]
    by_hour["p_roll7_h"] = ((P1.rolling(7, min_periods=4).mean().to_numpy() - loc[:, None]) / s2)
    by_hour["p_neg7_h"] = (P1 < 0).astype(float).rolling(7, min_periods=4).mean().to_numpy()
    dmean, dstd, dmin, dmax = P1.mean(axis=1), P1.std(axis=1), P1.min(axis=1), P1.max(axis=1)
    for w in (7, 28):
        r = {"min_periods": w // 2}
        by_day[f"vol_std{w}"] = np.sqrt((dstd**2).rolling(w, **r).mean() + dmean.rolling(w, **r).var()).to_numpy()
        by_day[f"vol_min{w}"] = (dmin.rolling(w, **r).min().to_numpy() - loc) / scale
        by_day[f"vol_max{w}"] = (dmax.rolling(w, **r).max().to_numpy() - loc) / scale
    by_day["lvl_loc"], by_day["lvl_scale"] = loc, scale

    # --- neighbour spreads (D-1 only) ---------------------------------------------------------
    for zone in ("de_lu", "be", "es"):
        spread = np.arcsinh((P1 - mats(f"price_{zone}").shift(1)).to_numpy() / s2)
        by_hour[f"sp_{zone}_h"] = spread
        by_day[f"sp_{zone}_mean"] = np.where(np.isfinite(spread).any(1), np.nanmean(
            np.where(np.isfinite(spread).any(1)[:, None], spread, 0.0), axis=1), np.nan)

    # --- realised RTE fundamentals (D-2, D-7), GW ----------------------------------------------
    G = {c: mats(c) for c in ("load", "nuclear", "wind", "solar", "hydro", "gas", "pumping", "co2")}
    residual = G["load"] - G["wind"] - G["solar"]
    vre_share = (G["wind"] + G["solar"]) / G["load"]
    for lag in (2, 7):
        by_hour[f"g_load_d{lag}_h"] = G["load"].shift(lag).to_numpy() / 1e3
        by_hour[f"g_resid_d{lag}_h"] = residual.shift(lag).to_numpy() / 1e3
        by_day[f"g_resid_d{lag}_mean"] = residual.mean(axis=1).shift(lag).to_numpy() / 1e3
        by_day[f"g_nuclear_d{lag}_mean"] = G["nuclear"].mean(axis=1).shift(lag).to_numpy() / 1e3
        by_day[f"g_vre_share_d{lag}_mean"] = vre_share.mean(axis=1).shift(lag).to_numpy()
        by_hour[f"g_vre_share_d{lag}_h"] = vre_share.shift(lag).to_numpy()
        by_hour[f"g_co2_d{lag}_h"] = G["co2"].shift(lag).to_numpy()
        by_day[f"g_co2_d{lag}_mean"] = G["co2"].mean(axis=1).shift(lag).to_numpy()
    for c in ("wind", "solar", "hydro", "gas", "pumping"):
        by_day[f"g_{c}_d2_mean"] = G[c].mean(axis=1).shift(2).to_numpy() / 1e3

    # --- day-ahead forecasts issued for D-1 (public since D-2) ----------------------------------
    F_load = mats("fc_load")
    F_vre = mats("fc_solar") + mats("fc_wind_on") + mats("fc_wind_off").fillna(0.0)
    F_res = F_load - F_vre
    by_hour["f1_load_h"] = F_load.shift(1).to_numpy() / 1e3
    by_hour["f1_vre_h"] = F_vre.shift(1).to_numpy() / 1e3
    by_hour["f1_resid_h"] = F_res.shift(1).to_numpy() / 1e3
    by_day["f1_resid_mean"] = F_res.mean(axis=1).shift(1).to_numpy() / 1e3
    by_day["f1_resid_vs_d7"] = (F_res.mean(axis=1).shift(1) - F_res.mean(axis=1).shift(7)).to_numpy() / 1e3

    if cfg.feature_set == "j1load":
        by_hour["f0_load_h"] = F_load.to_numpy() / 1e3
        by_day["f0_load_mean"] = F_load.mean(axis=1).to_numpy() / 1e3
        by_hour["f0_load_vs_d1_h"] = (F_load - F_load.shift(1)).to_numpy() / 1e3
        by_hour["f0_load_vs_d7_h"] = (F_load - F_load.shift(7)).to_numpy() / 1e3
    elif cfg.feature_set != "strict":
        raise ValueError(f"unknown feature_set {cfg.feature_set!r}")

    # --- calendar -------------------------------------------------------------------------------
    dow = days.day_of_week.to_numpy()
    for k in range(7):
        by_day[f"cal_dow{k}"] = (dow == k).astype(float)
    hol = is_holiday(days)
    by_day["cal_holiday"] = hol
    by_day["cal_holiday_prev"] = is_holiday(days - pd.Timedelta(days=1))
    by_day["cal_holiday_next"] = is_holiday(days + pd.Timedelta(days=1))
    by_day["cal_offday"] = np.maximum(hol, (dow >= 5).astype(float))
    doy = days.day_of_year.to_numpy() / 365.25 * 2 * np.pi
    for k in (1, 2):
        by_day[f"cal_doy_sin{k}"], by_day[f"cal_doy_cos{k}"] = np.sin(k * doy), np.cos(k * doy)
    by_day["cal_month"] = days.month.to_numpy().astype(float)

    # --- expand to the real delivery hours ---------------------------------------------------------
    idx = hourly_index(first, last)
    local = idx.tz_convert("Europe/Paris")
    d_idx = days.get_indexer(local.tz_localize(None).normalize())
    h_idx = local.hour.to_numpy()
    data: dict[str, np.ndarray] = {
        "delivery_date": days[d_idx], "hour_local": h_idx,
        "hour_idx": pd.Series(d_idx).groupby(d_idx).cumcount().to_numpy(),
        "loc": loc[d_idx], "scale": scale[d_idx], "y": hourly["price_fr"].reindex(idx).to_numpy(),
    }
    for name, m in by_hour.items():
        data[name] = m[d_idx, h_idx]
    for name, v in by_day.items():
        data[name] = v[d_idx]
    ang = 2 * np.pi * h_idx / 24
    data["cal_hour"] = h_idx.astype(float)
    data["cal_hour_sin"], data["cal_hour_cos"] = np.sin(ang), np.cos(ang)
    return pd.DataFrame(data, index=idx)


def feature_columns(panel: pd.DataFrame) -> list[str]:
    cols = [c for c in panel.columns if c not in META]
    unknown = [c for c in cols if not c.startswith(tuple(AVAILABILITY))]
    if unknown:
        raise ValueError(f"features without a declared availability time: {unknown}")
    return cols
