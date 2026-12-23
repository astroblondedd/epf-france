"""Burn-in hyperparameter selection. Reads nothing after 2023-12-31.

Run ``python -m src.tune``; it writes reports/burnin_tuning.csv. The chosen values are then written by
hand into src/config.py, so the scored window can never influence them.
"""
from __future__ import annotations

import dataclasses
import logging

import pandas as pd

from src.config import CFG, PROCESSED_DIR, REPORTS_DIR, Config
from src.eval.metrics import dispatch_metrics, forecast_metrics
from src.features.panel import build_panel
from src.models import conformal, lear, lgbm
from src.optimization import backtest


def _score(fc: pd.DataFrame, cfg: Config) -> dict[str, float]:
    ev = fc[fc["delivery_date"] >= pd.Timestamp(cfg.burnin_eval_start)]
    m = forecast_metrics(ev, cfg)
    return {k: m[k] for k in ("mae", "mean_pinball", "coverage_80", "winkler_80")}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    hourly = pd.read_parquet(PROCESSED_DIR / "hourly.parquet")
    hourly = hourly[hourly["delivery_date"] <= pd.Timestamp(CFG.burnin_eval_end)]
    panel = build_panel(hourly, CFG)
    span = (CFG.walk_start, CFG.burnin_eval_end)
    rows: list[dict] = []

    for w in (182, 365, 730):
        c = dataclasses.replace(CFG, lear_window_days=w)
        rows.append({"stage": "lear", "setting": f"window={w}", **_score(lear.forecast(panel, *span, c), c)})

    base: dict[str, pd.DataFrame] = {}
    for w in (365, 730):
        for leaves, child in ((31, 40), (15, 100), (7, 200), (4, 400)):
            p = {**CFG.lgbm_params, "num_leaves": leaves, "min_child_samples": child}
            c = dataclasses.replace(CFG, lgbm_window_days=w, lgbm_params=p)
            key = f"window={w}, leaves={leaves}, min_child={child}"
            base[key] = lgbm.forecast(panel, *span, c)
            rows.append({"stage": "lgbm", "setting": key, **_score(base[key], c)})
            logging.info(rows[-1])
    best = min((r for r in rows if r["stage"] == "lgbm"), key=lambda r: r["mean_pinball"])["setting"]

    cal: dict[str, pd.DataFrame] = {}
    for w in (60, 90, 180):
        for g in (0.005, 0.02, 0.05):
            c = dataclasses.replace(CFG, conformal_window_days=w, aci_gamma=g)
            key = f"window={w}, gamma={g}"
            cal[key], _ = conformal.conformalize(base[best], c)
            rows.append({"stage": "conformal", "setting": key, **_score(cal[key], c)})
    best_c = min((r for r in rows if r["stage"] == "conformal"), key=lambda r: r["winkler_80"])["setting"]

    for lam in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0):
        c = dataclasses.replace(CFG, risk_lambda=lam, test_start=CFG.burnin_eval_start)
        daily, _ = backtest.run(hourly, cal[best_c], c, CFG.burnin_eval_start, CFG.burnin_eval_end,
                                strategies=("stochastic_cvar", "oracle"))
        m = dispatch_metrics(daily, c.battery).set_index("strategy").loc["stochastic_cvar"]
        rows.append({"stage": "risk", "setting": f"lambda={lam}", "total_pnl_eur": m["total_pnl_eur"],
                     "cvar5pct_day_pnl_eur": m["cvar5pct_day_pnl_eur"], "daily_sharpe": m["daily_sharpe"]})
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "burnin_tuning.csv", index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
