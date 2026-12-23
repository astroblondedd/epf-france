"""Perturbation-based causality audit on the full pipeline."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import QCOLS, REPORTS_DIR, Config
from src.features.panel import AVAILABILITY, build_panel, feature_columns
from src.models import walkforward
from src.optimization import backtest

log = logging.getLogger(__name__)
PRICES = ["price_fr", "price_de_lu", "price_be", "price_es"]
GRID = ["load", "nuclear", "wind", "solar", "hydro", "gas", "pumping", "co2"]
FORECASTS = ["load_fc_j1", "fc_load", "fc_solar", "fc_wind_on", "fc_wind_off"]


def perturb(hourly: pd.DataFrame, cut: pd.Timestamp, feature_set: str, seed: int = 0) -> pd.DataFrame:
    """Corrupt everything that is not public at 11:00 on the day before ``cut``.

    * prices of every zone, delivery days >= T
    * realised grid series, delivery days >= T-1 (stricter than >= T: D-1 is incomplete at 11:00)
    * day-ahead forecasts, delivery days >= T; for the "j1load" set the load forecast *of* day T is a
      legitimate input, so load forecasts are corrupted from T+1
    """
    rng = np.random.default_rng(seed)
    out = hourly.copy()
    d = out["delivery_date"]

    def corrupt(cols: list[str], mask: pd.Series) -> None:
        for c in cols:
            n = int(mask.sum())
            out.loc[mask, c] = -3.0 * out.loc[mask, c].fillna(0.0) + rng.normal(500.0, 400.0, n)

    one = pd.Timedelta(days=1)
    corrupt(PRICES, d >= cut)
    corrupt(GRID, d >= cut - one)
    load_fc = ["load_fc_j1", "fc_load"]
    corrupt([c for c in FORECASTS if c not in load_fc], d >= cut)
    corrupt(load_fc, d >= (cut + one if feature_set == "j1load" else cut))
    return out


@dataclass
class Artefacts:
    panel: pd.DataFrame
    forecasts: dict[str, pd.DataFrame]
    schedules: pd.DataFrame


def run_pipeline(hourly: pd.DataFrame, cfg: Config, start: pd.Timestamp, end: pd.Timestamp,
                 dispatch_from: pd.Timestamp) -> Artefacts:
    """The production code path, restricted to a short walk-forward window."""
    panel = build_panel(hourly, cfg)
    fcs, _ = walkforward.run(panel, cfg, str(start.date()), str(end.date()))
    _, sched = backtest.run(hourly, fcs["lgbm_cqr"], cfg, str(dispatch_from.date()), str(end.date()),
                            strategies=("naive_tou", "deterministic_lp", "stochastic_cvar"))
    return Artefacts(panel, fcs, sched)


def _max_diff(a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> float:
    """Largest absolute change; a value that appears or disappears counts as infinite."""
    x, y = a[cols].to_numpy(float), b[cols].to_numpy(float)
    if x.shape != y.shape or (np.isnan(x) != np.isnan(y)).any():
        return float("inf")
    return float(np.nanmax(np.abs(x - y))) if x.size else 0.0


def compare(base: Artefacts, pert: Artefacts, cut: pd.Timestamp) -> list[dict]:
    """Differences on days <= T (must be exactly 0) and on days > T (must not be 0)."""
    rows = []

    def add(name: str, a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> None:
        past_a, past_b = (x[x["delivery_date"] <= cut] for x in (a, b))
        fut_a, fut_b = (x[x["delivery_date"] > cut] for x in (a, b))
        rows.append({"cut": cut, "artefact": name, "values_checked": past_a[cols].size,
                     "max_change_until_T": _max_diff(past_a, past_b, cols),
                     "max_change_after_T": _max_diff(fut_a, fut_b, cols)})

    add("features", base.panel, pert.panel, ["loc", "scale", *feature_columns(base.panel)])
    for m in base.forecasts:
        add(f"forecast: {m}", base.forecasts[m], pert.forecasts[m], list(QCOLS))
    for s in base.schedules["strategy"].unique():
        a, b = (x.schedules[x.schedules["strategy"] == s] for x in (base, pert))
        add(f"schedule: {s}", a, b, ["charge", "discharge", "soc_end"])
    return rows


def audit(hourly: pd.DataFrame, cfg: Config, cuts: list[str], warmup_days: int = 49,
          after_days: int = 3) -> pd.DataFrame:
    rows = []
    for c in cuts:
        cut = pd.Timestamp(c)
        start, end = cut - pd.Timedelta(days=warmup_days), cut + pd.Timedelta(days=after_days)
        # Drop later data so both runs are quick; it is beyond the window either way.
        h = hourly[hourly["delivery_date"] <= end]
        dispatch_from = cut - pd.Timedelta(days=6)
        base = run_pipeline(h, cfg, start, end, dispatch_from)
        pert = run_pipeline(perturb(h, cut, cfg.feature_set), cfg, start, end, dispatch_from)
        rows += compare(base, pert, cut)
        log.info("leakage audit, cut %s done", c)
    return pd.DataFrame(rows)


def passed(res: pd.DataFrame) -> bool:
    # The fixed time-of-use schedule never reacts to new data, so it has no positive control.
    ctrl = res[res["artefact"] != "schedule: naive_tou"]
    return bool((res["max_change_until_T"] == 0).all() and (ctrl["max_change_after_T"] > 0).all())


def write_report(res: pd.DataFrame, cfg: Config, extra: pd.DataFrame | None = None) -> None:
    def table(r: pd.DataFrame) -> list[str]:
        lines = ["| Cut T | Artefact | Values checked (days <= T) | Max change, days <= T | Max change, days > T |",
                 "|---|---|---:|---:|---:|"]
        for x in r.itertuples():
            lines.append(f"| {x.cut:%Y-%m-%d} | {x.artefact} | {x.values_checked:,} | "
                         f"{x.max_change_until_T:g} | {x.max_change_after_T:.4g} |")
        return lines

    ok = passed(res) and (extra is None or passed(extra))
    n = int(res["values_checked"].sum()) + (0 if extra is None else int(extra["values_checked"].sum()))
    lines = [
        "# Leakage audit", "",
        f"**Result: {'PASS' if ok else 'FAIL'}.** {n:,} values compared bit for bit on real data.", "",
        "## Protocol", "",
        "For each cut day T the whole production path (features, model fitting, four forecasts, scenarios, "
        "dispatch) runs twice: once on the real data, once after corrupting everything that is not public at "
        "11:00 Europe/Paris on T-1:", "",
        "- all day-ahead prices (FR, DE-LU, BE, ES) for delivery days >= T;",
        "- all realised RTE series for delivery days >= T-1, which is stricter than >= T because day T-1 is "
        "still running at 11:00;",
        "- all archived day-ahead forecasts for delivery days >= T.", "",
        "The corruption is `x -> -3x + N(500, 400)`. Every output for days <= T must be **exactly** unchanged "
        "(difference 0, no tolerance). As a positive control, outputs after T must change, which proves the "
        "test can see the data (`inf` means a missing value was filled by the corruption). The time-of-use schedule "
        "is fixed, so it has no positive control.", "",
        "The test suite also plants a deliberate leak (same-day price as a feature) and checks it is caught.", "",
        f"## Headline feature set (`{cfg.feature_set}`)", "", *table(res), "",
    ]
    if extra is not None:
        lines += ["## Sensitivity feature set (`j1load`)", "",
                  "The load forecast for day T itself is an allowed input here, so load forecasts are corrupted "
                  "from T+1. This test cannot prove when that forecast was published; see `data_audit.md`.", "",
                  *table(extra), ""]
    lines += ["## Declared availability of every feature family", "",
              "| Prefix | Source | Latest delivery day used | Public since |", "|---|---|---|---|"]
    lines += [f"| `{k}` | {s} | {d} | {t} |" for k, (s, d, t) in AVAILABILITY.items()]
    lines += ["", "## What this audit does not cover", "",
              "- **Data vintages.** RTE consolidated series are revised after the fact. The lags are safe in time, "
              "but the values may differ slightly from what the real-time feed showed on the day.",
              "- **Long memory.** Each audit run starts its walk-forward 49 days before T to stay fast. The code path is "
              "the production one, but calibration windows are shorter than in the full backtest.",
              "- **Hyperparameters.** They were chosen on 2023 only (`reports/burnin_tuning.csv`); that is a "
              "matter of protocol, not something a perturbation can test.", ""]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "leakage_audit.md").write_text("\n".join(lines))
