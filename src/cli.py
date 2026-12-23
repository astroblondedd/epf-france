"""End-to-end pipeline:  python -m src.cli [--current] [--end YYYY-MM-DD]"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import time

import pandas as pd

from src.config import CFG, PROCESSED_DIR, QCOLS, REPORTS_DIR, Config
from src.data import audit as data_audit
from src.data.build import load_or_build
from src.eval import figures, leakage
from src.eval.metrics import block_bootstrap_diff, dispatch_metrics, forecast_metrics, pinball
from src.features.panel import build_panel
from src.models import walkforward
from src.optimization import backtest

log = logging.getLogger("pipeline")
# Ordinary days, both DST changes, and the first 15-minute delivery days.
AUDIT_CUTS = ["2024-03-31", "2024-10-27", "2025-05-11", "2025-10-01", "2026-08-15"]


def test_window(fcs: dict[str, pd.DataFrame], cfg: Config) -> dict[str, pd.DataFrame]:
    """Restrict every model to the same scored hours: test period, price known, all models present."""
    ok = None
    for df in fcs.values():
        good = df.index[(df["delivery_date"] >= pd.Timestamp(cfg.test_start)) & df["y"].notna() & df["q50"].notna()]
        ok = good if ok is None else ok.intersection(good)
    return {m: df.loc[ok] for m, df in fcs.items()}


def forecast_tables(fcs: dict[str, pd.DataFrame], cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    scored = test_window(fcs, cfg)
    total = pd.DataFrame([{"model": m, **forecast_metrics(df, cfg)} for m, df in scored.items()])
    by_year = pd.DataFrame([{"model": m, "year": y, **forecast_metrics(g, cfg)}
                            for m, df in scored.items() for y, g in df.groupby(df["delivery_date"].dt.year)])
    return total, by_year


def dispatch_tables(daily: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    total = dispatch_metrics(daily, cfg.battery)
    parts = [dispatch_metrics(g, cfg.battery).assign(year=y) for y, g in daily.groupby(daily["delivery_date"].dt.year)]
    return total, pd.concat(parts, ignore_index=True)


def forecast_significance(fcs: dict[str, pd.DataFrame], cfg: Config) -> pd.DataFrame:
    """Daily mean pinball loss of each model minus LEAR's, with weekly block-bootstrap intervals."""
    loss = pd.DataFrame({m: pd.Series(pinball(df["y"].to_numpy(), df[list(QCOLS)].to_numpy()).mean(axis=1))
                         .groupby(df["delivery_date"].to_numpy()).mean() for m, df in test_window(fcs, cfg).items()})
    rows = []
    for m in loss.columns.drop("lear"):
        d, lo, hi = block_bootstrap_diff(loss[m].to_numpy(), loss["lear"].to_numpy())
        rows.append({"comparison": f"{m} minus lear", "mean_pinball_diff": d, "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


def significance(daily: pd.DataFrame) -> pd.DataFrame:
    """Paired daily PnL differences with weekly block-bootstrap intervals."""
    p = daily.pivot(index="delivery_date", columns="strategy", values="pnl_eur").dropna()
    rows = []
    for a, b in (("deterministic_lp", "naive_tou"), ("stochastic_cvar", "naive_tou"),
                 ("stochastic_cvar", "deterministic_lp")):
        m, lo, hi = block_bootstrap_diff(p[a].to_numpy(), p[b].to_numpy())
        rows.append({"comparison": f"{a} minus {b}", "mean_eur_per_day": m, "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


def run(end: str | None, current: bool, cfg: Config = CFG) -> bool:
    t0 = time.time()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    hourly, native = load_or_build(end, refresh=current, cfg=cfg)
    data_audit.write_report(hourly, native)
    log.info("[%4.0fs] data ready: %s to %s", time.time() - t0, hourly["delivery_date"].min().date(),
             hourly["delivery_date"].max().date())

    panel = build_panel(hourly, cfg)
    panel.to_parquet(PROCESSED_DIR / "panel.parquet")
    fcs, trace = walkforward.run(panel, cfg)
    pd.concat(fcs.values()).to_parquet(PROCESSED_DIR / "forecasts.parquet")
    trace.to_parquet(PROCESSED_DIR / "aci_trace.parquet")
    fc_total, fc_year = forecast_tables(fcs, cfg)
    fc_total.to_csv(REPORTS_DIR / "forecast_comparison.csv", index=False, float_format="%.4f")
    fc_year.to_csv(REPORTS_DIR / "forecast_by_year.csv", index=False, float_format="%.4f")
    forecast_significance(fcs, cfg).to_csv(REPORTS_DIR / "forecast_significance.csv", index=False, float_format="%.4f")
    log.info("[%4.0fs] forecasts done", time.time() - t0)

    daily, sched = backtest.run(hourly, fcs["lgbm_cqr"], cfg)
    daily.to_parquet(PROCESSED_DIR / "dispatch_daily.parquet")
    sched.to_parquet(PROCESSED_DIR / "dispatch_schedules.parquet")
    d_total, d_year = dispatch_tables(daily, cfg)
    d_total.to_csv(REPORTS_DIR / "dispatch_comparison.csv", index=False, float_format="%.4f")
    d_year.to_csv(REPORTS_DIR / "dispatch_by_year.csv", index=False, float_format="%.4f")
    sig = significance(daily)
    sig.to_csv(REPORTS_DIR / "dispatch_significance.csv", index=False, float_format="%.2f")
    log.info("[%4.0fs] dispatch done", time.time() - t0)

    alt = dataclasses.replace(cfg, feature_set="j1load")
    alt_fcs, _ = walkforward.run(build_panel(hourly, alt), alt, models=("lear", "lgbm_cqr"))
    alt_total, _ = forecast_tables(alt_fcs, alt)
    pd.concat([fc_total[fc_total["model"].isin(alt_fcs)].assign(feature_set="strict"),
               alt_total.assign(feature_set="j1load")]).to_csv(
        REPORTS_DIR / "feature_set_sensitivity.csv", index=False, float_format="%.4f")
    log.info("[%4.0fs] feature-set sensitivity done", time.time() - t0)

    scored = test_window(fcs, cfg)
    figures.fan_chart(scored["lgbm_cqr"])
    figures.calibration(scored)
    figures.cumulative_pnl(daily, cfg.battery.power_mw)

    last = hourly["delivery_date"].max() - pd.Timedelta(days=3)
    cuts = [c for c in AUDIT_CUTS if pd.Timestamp(c) <= last]
    res = leakage.audit(hourly, cfg, cuts)
    extra = leakage.audit(hourly, alt, cuts[-1:])
    leakage.write_report(res, cfg, extra)
    ok = leakage.passed(res) and leakage.passed(extra)
    log.info("[%4.0fs] leakage audit: %s", time.time() - t0, "PASS" if ok else "FAIL")

    pd.set_option("display.width", 220, "display.max_columns", 30)
    for title, df in (("forecast_comparison", fc_total), ("dispatch_comparison", d_total), ("dispatch_significance", sig)):
        print(f"\n=== {title} ===\n{df.round(3).to_string(index=False)}")
    print(f"\nLeakage audit: {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--current", action="store_true", help="re-fetch recent, still-revisable data")
    ap.add_argument("--end", help="last delivery day (default: yesterday, Europe/Paris)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    raise SystemExit(0 if run(args.end, args.current) else 1)


if __name__ == "__main__":
    main()
