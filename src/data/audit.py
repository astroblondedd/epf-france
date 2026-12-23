"""Generate reports/data_audit.md from the native and hourly data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import REPORTS_DIR, TZ, ZONES
from src.data.build import EC_COLS, FC_COLS, GRID_COLS
from src.data.timeutils import hourly_index, hours_in_day


def resolution_switch(s: pd.Series) -> tuple[pd.Timestamp | None, pd.Series]:
    """First Paris delivery day with 15-min prices, and daily count of native observations."""
    s = s.dropna()
    day = s.index.tz_convert(TZ).tz_localize(None).normalize()
    n = s.groupby(day).size()
    q = n[n > 30]
    return (q.index[0] if len(q) else None), n


def _md(df: pd.DataFrame, fmt: dict[str, str] | None = None) -> list[str]:
    fmt = fmt or {}
    out = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for r in df.itertuples(index=False):
        cells = [format(v, fmt[c]) if c in fmt and pd.notna(v) else ("n/a" if pd.isna(v) else str(v))
                 for c, v in zip(df.columns, r)]
        out.append("| " + " | ".join(cells) + " |")
    return out


def summarise(hourly: pd.DataFrame, native: dict) -> dict:
    start, end = hourly["delivery_date"].min(), hourly["delivery_date"].max()
    year = hourly["delivery_date"].dt.year
    p = hourly["price_fr"]
    neg = pd.DataFrame({
        "Year": sorted(year.unique()),
        "Hours": p.groupby(year).count().to_numpy(),
        "Negative hours": (p < 0).groupby(year).sum().to_numpy(),
        "Share %": (100 * (p < 0).groupby(year).sum() / p.groupby(year).count()).to_numpy(),
        "Zero or below": (p <= 0).groupby(year).sum().to_numpy(),
        "Mean": p.groupby(year).mean().to_numpy(), "Std": p.groupby(year).std().to_numpy(),
        "Min": p.groupby(year).min().to_numpy(), "Max": p.groupby(year).max().to_numpy(),
    })
    size = hourly.groupby("delivery_date").size()
    have = hourly.groupby("delivery_date")["price_fr"].count()
    dst = size[size != 24]
    dst_df = pd.DataFrame({"Delivery day": dst.index.strftime("%Y-%m-%d"), "Expected hours": dst.to_numpy(),
                           "FR price hours": have[dst.index].to_numpy(),
                           "RTE load hours": hourly.groupby("delivery_date")["load"].count()[dst.index].to_numpy()})
    cov = []
    for c in [*ZONES.values(), *GRID_COLS, *FC_COLS, *EC_COLS]:
        s = hourly[c]
        ok = s.dropna()
        cov.append({"Series": c, "Missing hours": int(s.isna().sum()), "Missing %": 100 * float(s.isna().mean()),
                    "First": ok.index[0].tz_convert(TZ).strftime("%Y-%m-%d") if len(ok) else None,
                    "Last": ok.index[-1].tz_convert(TZ).strftime("%Y-%m-%d") if len(ok) else None})
    switches = {z: resolution_switch(native["prices"][c]) for z, c in ZONES.items()}
    miss = hourly.loc[p.isna(), "delivery_date"].dt.strftime("%Y-%m-%d").value_counts().sort_index()
    both = hourly[["nuclear", "ec_nuclear"]].dropna()
    fc = hourly[["load", "load_fc_j1", "fc_load"]].dropna()
    return {
        "start": start, "end": end, "expected": len(hourly_index(start, end)), "rows": len(hourly),
        "neg": neg, "dst": dst_df, "coverage": pd.DataFrame(cov), "switches": switches, "missing_price": miss,
        "nuc_corr": both.corr().iloc[0, 1] if len(both) > 2 else np.nan,
        "nuc_bias": float((both["nuclear"] - both["ec_nuclear"]).mean()) if len(both) else np.nan,
        "fc_mape": {c: float(100 * ((fc[c] - fc["load"]).abs() / fc["load"]).mean()) for c in ("load_fc_j1", "fc_load")},
        "fc_same": float((fc["load_fc_j1"] - fc["fc_load"]).abs().median()) if len(fc) else np.nan,
        "sources": hourly["grid_source"].value_counts(dropna=False).to_dict(),
        "tr_start": hourly.loc[hourly["grid_source"] == "tr", "delivery_date"].min(),
        "odd_quarters": int(hourly["n_obs_fr"].isin([2, 3]).sum()),
    }


def _rte_gap_note(hourly: pd.DataFrame) -> list[str]:
    miss = hourly[hourly["load"].isna()]
    if miss.empty:
        return []
    stamps = ", ".join(t.strftime("%Y-%m-%d %H:%M") for t in miss.index[:12])
    n25 = int((miss.groupby("delivery_date").size().index.map(hours_in_day) == 25).sum())
    return [f"RTE gaps: {len(miss)} hours, {n25} of the affected days being 25-hour days (UTC stamps: {stamps}). "
            "On those days RTE publishes a single 02:00 local hour, so the repeated hour has a price but no grid data. "
            "The lag matrices use the hour that exists; CO2 accounting interpolates the missing intensity.", ""]


def quarter_hour_check(native_fr: pd.Series, hourly: pd.DataFrame) -> tuple[int, float]:
    """Hours with four quarter-prices, and the largest gap between table and an independent mean."""
    s = native_fr.dropna()
    df = pd.DataFrame({"p": s.to_numpy(), "m": s.index.minute, "h": s.index.floor("h")})
    w = df.pivot(index="h", columns="m", values="p")
    if not {0, 15, 30, 45}.issubset(w.columns):
        return 0, 0.0
    w = w[[0, 15, 30, 45]].dropna()
    ours = hourly["price_fr"].reindex(w.index)
    return len(w), float((w.sum(axis=1) / 4 - ours).abs().max())


def write_report(hourly: pd.DataFrame, native: dict) -> dict:
    a = summarise(hourly, native)
    switch, counts = a["switches"]["FR"]
    n4, gap = quarter_hour_check(native["prices"]["price_fr"], hourly)
    L = ["# Data audit", "",
         f"Delivery days {a['start']:%Y-%m-%d} to {a['end']:%Y-%m-%d} (Europe/Paris), stored on a UTC hourly index: "
         f"{a['rows']:,} rows, {a['expected']:,} expected.", "",
         "## Sources", "",
         "| Data | Source | Used as |", "|---|---|---|",
         "| Day-ahead prices FR, DE-LU, BE, ES | Energy-Charts `/price` | target (FR); lagged features only |",
         "| Load, nuclear, wind, solar, hydro, gas, pumping, CO2 intensity | RTE eCO2mix on ODRE "
         "(`eco2mix-national-cons-def`, then `eco2mix-national-tr`) | features lagged to D-2 and D-7; CO2 accounting |",
         "| Day-ahead load, solar, wind forecasts | Energy-Charts `/public_power_forecast`, `forecast_type=day-ahead` "
         "| features for delivery day D-1; load forecast of D in the sensitivity run only |",
         "| Generation by source | Energy-Charts `/public_power` | cross-check only |", "",
         f"RTE rows by origin: {', '.join(f"{'no data' if pd.isna(k) else k}: {v:,} h" for k, v in a['sources'].items())}."
         + (f" The real-time feed takes over on {a['tr_start']:%Y-%m-%d}." if pd.notna(a["tr_start"]) else ""),
         f"RTE and Energy-Charts nuclear output agree: correlation {a['nuc_corr']:.4f}, mean gap {a['nuc_bias']:.0f} MW.", "",
         "## Missing hours", "", *_md(a["coverage"], {"Missing %": ".2f"}), ""]
    if len(a["missing_price"]):
        L += ["Days with missing FR prices: " + ", ".join(f"{d} ({n} h)" for d, n in a["missing_price"].items()) + ".", ""]
    else:
        L += ["No FR price hour is missing.", ""]
    L += ["Missing values are never filled in the stored table. Models impute a missing feature with its training-window "
          "median (LEAR) or handle it natively (LightGBM). Hours without an actual price are not scored.", "",
          "## Daylight saving time", "", *_md(a["dst"]), "",
          *_rte_gap_note(hourly),
          "Every real delivery hour is forecast, scored and dispatched, so spring days have 23 rows and autumn days 25. "
          "Only the 24-column lag matrices need a convention: the skipped 02:00 hour is the mean of 01:00 and 03:00, "
          "and the repeated 02:00 hour is averaged.", "",
          "## Switch to 15-minute prices (SDAC, 1 October 2025)", ""]
    for z, (d, _) in a["switches"].items():
        L.append(f"- {z}: first delivery day with 15-minute prices is {d:%Y-%m-%d}." if d is not None
                 else f"- {z}: no 15-minute prices in the source.")
    if switch is not None:
        prev = switch - pd.Timedelta(days=1)
        L += ["", f"FR native observations per day: {counts.get(prev, 0)} on {prev:%Y-%m-%d}, {counts[switch]} on {switch:%Y-%m-%d}.",
              f"All {n4:,} quarter-hourly FR hours were recomputed independently as the sum of four quarters over 4; "
              f"largest difference from the table: {gap:.2g} EUR/MWh. Hours with only two or three quarters: {a['odd_quarters']}; "
              "such hours would be set to missing, not averaged."]
    L += ["", "## Negative prices by year (FR, EUR/MWh)", "",
          *_md(a["neg"], {"Share %": ".2f", "Mean": ".1f", "Std": ".1f", "Min": ".1f", "Max": ".1f"}), "",
          "## Genuine forecasts versus realised values", "",
          "| Variable | Type | Public before D-1 11:00? | Use |", "|---|---|---|---|",
          "| Prices, delivery day D-1 and earlier | realised auction result | yes, since D-2 ~13:00 | headline |",
          "| RTE load, nuclear, wind, solar, hydro, gas, pumping, CO2 | realised | yes for D-2 and earlier; D-1 is incomplete | headline, D-2 and D-7 |",
          "| Day-ahead load, wind, solar forecast **for D-1** | genuine forecast | yes, legal deadline D-2 18:00 | headline |",
          "| Day-ahead load forecast **for D** | genuine forecast | legal deadline is two hours before gate closure (D-1 10:00) | sensitivity run only |",
          "| Day-ahead wind and solar forecast **for D** | genuine forecast | **no**: legal deadline is D-1 18:00, after the auction | not used |",
          "| RTE `prevision_j1` **for D** | genuine forecast | RTE does not document the publication hour | not used as a feature |", "",
          "The deadlines come from Regulation (EU) 543/2013: article 6(2)(b) for load, article 14(2)(d) for wind and solar. "
          "Neither portal archives the publication time of each value, so a later revision of the load forecast cannot be "
          "excluded. For that reason the headline results use the strictly lagged set, and the run with the day-D load "
          "forecast is reported separately in `reports/feature_set_sensitivity.csv`.", "",
          f"Load forecast accuracy (MAPE against realised load): RTE J-1 {a['fc_mape']['load_fc_j1']:.2f}%, Energy-Charts "
          f"{a['fc_mape']['fc_load']:.2f}%. Median gap between the two: {a['fc_same']:.0f} MW.", "",
          "## Other caveats", "",
          "- Consolidated RTE data are revised after real time, so lagged features can differ slightly from what was visible on the day.",
          "- `taux_co2` is RTE's estimate of *average* production intensity. CO2 results built on it are not marginal abatement.",
          "- The archive has no day-ahead offshore wind forecast before the first date shown above. It counts as zero until then; "
          "French offshore output was small at the time.",
          "- RTE data exclude Corsica. Realised RTE data are half-hourly (consolidated) or 15-minute (real time) and are averaged by hour.", ""]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "data_audit.md").write_text("\n".join(L))
    return a
