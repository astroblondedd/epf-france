"""Freeze the Phase 1 results into the small files the web app and the daily jobs read:
``python -m app.build_bundle`` (after ``python -m src.cli``).

* ``backtest.npz``, ``backtest.json``: every out-of-sample day, for the API;
* ``history.parquet``, ``lgbm_history.parquet``: the starting point of the live forecast, for the jobs only.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from app.api.settings import BUNDLE_DIR
from app.live import HISTORY, LGBM_HISTORY, model_version
from src.config import CFG, PROCESSED_DIR, QCOLS, REPORTS_DIR, ZONES
from src.data.build import FC_COLS, GRID_COLS
from src.eval.metrics import pinball
from src.models.scenarios import ScenarioGenerator, prob_below
from src.optimization.backtest import tou_profile

MAX_HOURS = 25
STRATEGIES = {"lp": "deterministic_lp", "cvar": "stochastic_cvar", "tou": "naive_tou", "oracle": "oracle"}
TABLES = ("forecast_comparison", "dispatch_comparison", "dispatch_by_year", "forecast_by_year",
          "forecast_significance", "dispatch_significance", "feature_set_sensitivity")


def day_arrays(fc: pd.DataFrame, schedules: pd.DataFrame) -> tuple[dict[str, np.ndarray], list[dict]]:
    generator = ScenarioGenerator(fc, CFG)
    scored = fc[(fc["delivery_date"] >= CFG.test_start) & fc["y"].notna()]
    days = pd.DatetimeIndex(scored["delivery_date"].unique())
    shape = (len(days), MAX_HOURS)
    a = {"start": days.tz_localize("Europe/Paris").as_unit("s").astype("int64").to_numpy(),
         "n_hours": np.zeros(len(days), np.int16),
         "hour_local": np.zeros(shape, np.int8), "y": np.full(shape, np.nan), "p_negative": np.full(shape, np.nan, "f4"),
         "q": np.full((*shape, 5), np.nan, "f4"),
         "scenarios": np.full((len(days), CFG.n_scenarios, MAX_HOURS), np.nan, "f4"),
         "charge": np.full((len(days), 4, MAX_HOURS), np.nan), "discharge": np.full((len(days), 4, MAX_HOURS), np.nan)}
    plans = {k: g for k, g in schedules.groupby(["delivery_date", "strategy"])}
    rows = []
    for i, (day, g) in enumerate(scored.groupby("delivery_date")):
        n, y, q = len(g), g["y"].to_numpy(), g[list(QCOLS)].to_numpy()
        a["n_hours"][i], a["hour_local"][i, :n], a["y"][i, :n], a["q"][i, :n] = n, g["hour_local"], y, q
        a["p_negative"][i, :n] = prob_below(q, 0.0, generator.tails(day)[0])
        a["scenarios"][i, :, :n] = generator.sample(day)
        for k, name in enumerate(STRATEGIES.values()):
            plan = plans[day, name]
            a["charge"][i, k, :n], a["discharge"][i, k, :n] = plan["charge"], plan["discharge"]
        inside = (y >= q[:, 0]) & (y <= q[:, 4])
        loss = float(pinball(y, q).mean())
        rows.append({"delivery_date": f"{day:%Y-%m-%d}", "n_hours": n, "hours_covered": int(inside.sum()),
                     "mae": round(float(np.abs(y - q[:, 2]).mean()), 4), "pinball": round(loss, 4),
                     "crps": round(2 * loss, 4), "coverage_80": round(float(inside.mean()), 4)})
    return a, rows


def negative_prices(hourly: pd.DataFrame) -> list[dict]:
    p, year = hourly["price_fr"], hourly["delivery_date"].dt.year
    return [{"year": int(y), "hours": int(len(g)), "negative": int((g < 0).sum()), "min": round(float(g.min()), 1),
             "max": round(float(g.max()), 1), "mean": round(float(g.mean()), 1)} for y, g in p.groupby(year)]


def main() -> None:
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    hourly = pd.read_parquet(PROCESSED_DIR / "hourly.parquet")
    forecasts = pd.read_parquet(PROCESSED_DIR / "forecasts.parquet")
    daily = pd.read_parquet(PROCESSED_DIR / "dispatch_daily.parquet")
    schedules = pd.read_parquet(PROCESSED_DIR / "dispatch_schedules.parquet")

    keep = [*ZONES.values(), *GRID_COLS, *FC_COLS, "delivery_date", "hour_local", "hour_idx"]
    hourly[keep].to_parquet(HISTORY, compression="zstd")
    forecasts[forecasts["model"] == "lgbm"].to_parquet(LGBM_HISTORY, compression="zstd")

    arrays, rows = day_arrays(forecasts[forecasts["model"] == "lgbm_cqr"], schedules)
    pnl = daily.pivot(index="delivery_date", columns="strategy", values="pnl_eur")
    for row in rows:
        row |= {f"pnl_{k}": round(float(pnl.at[pd.Timestamp(row["delivery_date"]), v]), 2) for k, v in STRATEGIES.items()}
    np.savez_compressed(BUNDLE_DIR / "backtest.npz", **arrays)

    leakage = (REPORTS_DIR / "leakage_audit.md").read_text()
    found = re.search(r"\*\*Result: (\w+)\.\*\* ([\d,]+) values", leakage)
    tables = {t: json.loads(pd.read_csv(REPORTS_DIR / f"{t}.csv").to_json(orient="records")) for t in TABLES}
    document = {"model_version": model_version(), "tou_profile": tou_profile(hourly, CFG).round(4).tolist(),
                "days": rows, "tables": tables, "negative_prices": negative_prices(hourly),
                "leakage": {"result": found[1], "values_checked": int(found[2].replace(",", ""))}}
    (BUNDLE_DIR / "backtest.json").write_text(json.dumps(document, separators=(",", ":"), allow_nan=False))
    for f in sorted(BUNDLE_DIR.iterdir()):
        print(f"{f.name:24s} {f.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
