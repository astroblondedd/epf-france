"""Forecast and dispatch metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import QCOLS, QUANTILES, Battery, Config
from src.models.scenarios import prob_below

_Q = np.array(QUANTILES)


def pinball(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Pinball loss per (observation, quantile level)."""
    e = y[:, None] - q
    return np.maximum(_Q * e, (_Q - 1) * e)


def winkler(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    return (hi - lo) + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def f1(actual: np.ndarray, predicted: np.ndarray) -> float:
    tp = float(np.sum(actual & predicted))
    denom = 2 * tp + np.sum(~actual & predicted) + np.sum(actual & ~predicted)
    return 2 * tp / denom if denom else float("nan")


def forecast_metrics(fc: pd.DataFrame, cfg: Config) -> dict[str, float]:
    df = fc.dropna(subset=["y", *QCOLS])
    y, q = df["y"].to_numpy(), df[list(QCOLS)].to_numpy()
    pl = pinball(y, q)
    neg = y < 0
    p_neg = prob_below(q, 0.0, cfg.tail_default)
    k = max(1, int(round(0.05 * len(y))))
    top_actual = np.zeros(len(y), bool)
    top_actual[np.argsort(-y, kind="stable")[:k]] = True
    top_pred = np.zeros(len(y), bool)
    top_pred[np.argsort(-q[:, 2], kind="stable")[:k]] = True
    return {
        "n_hours": len(y),
        "mae": float(np.abs(y - q[:, 2]).mean()),
        "rmse": float(np.sqrt(((y - q[:, 2]) ** 2).mean())),
        "mean_pinball": float(pl.mean()),
        "crps_approx": float(2 * pl.mean()),  # CRPS = 2 * integral of the pinball loss over tau
        "coverage_80": float(((y >= q[:, 0]) & (y <= q[:, 4])).mean()),
        "coverage_50": float(((y >= q[:, 1]) & (y <= q[:, 3])).mean()),
        "width_80": float((q[:, 4] - q[:, 0]).mean()),
        "winkler_80": float(winkler(y, q[:, 0], q[:, 4]).mean()),
        "neg_price_f1": f1(neg, q[:, 2] < 0),
        "neg_price_brier": float(((p_neg - neg) ** 2).mean()),
        "top5pct_spike_capture": float((top_actual & top_pred).sum() / k),
    }


def dispatch_metrics(daily: pd.DataFrame, bat: Battery) -> pd.DataFrame:
    """One row per strategy over the days on which every strategy has a settled PnL."""
    pnl = daily.pivot(index="delivery_date", columns="strategy", values="pnl_eur").dropna()
    d = daily[daily["delivery_date"].isin(pnl.index)]
    years = len(pnl) / 365.25
    rows = []
    for name, g in d.groupby("strategy", sort=False):
        x = g["pnl_eur"].to_numpy()
        k = max(1, int(np.ceil(0.05 * len(x))))
        worst = np.sort(x)[:k]
        sharpe = x.mean() / x.std(ddof=1)
        rows.append({
            "strategy": name, "days": len(x), "total_pnl_eur": x.sum(),
            "annualized_eur_per_mw_yr": x.sum() / years / bat.power_mw,
            "pct_of_oracle": 100 * x.sum() / pnl["oracle"].sum() if "oracle" in pnl else np.nan,
            "daily_sharpe": sharpe, "annualized_sharpe": sharpe * np.sqrt(365.25),
            "worst5pct_day_pnl_eur": worst[-1], "cvar5pct_day_pnl_eur": worst.mean(),
            "loss_days_pct": 100 * float((x < 0).mean()),
            "cycles_per_day": g["cycles"].mean(), "co2_avoided_t": g["co2_avoided_t"].sum(),
        })
    return pd.DataFrame(rows)


def block_bootstrap_diff(a: np.ndarray, b: np.ndarray, block: int = 7, n_boot: int = 5000,
                         seed: int = 0) -> tuple[float, float, float]:
    """Mean of a-b with a 95% moving-block bootstrap interval (weekly blocks keep autocorrelation)."""
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(n_boot, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
