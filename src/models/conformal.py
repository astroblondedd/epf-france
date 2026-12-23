"""Adaptive conformalised quantile regression on top of the LightGBM quantiles.

Asymmetric CQR (Romano et al. 2019) with the adaptive miscoverage update of Gibbs & Candes (2021).
Each quantile tau below the median uses the score  E = (q_tau - y) / s,  each one above it
E = (y - q_tau) / s,  where s is the causal price scale of the delivery day. On day D the correction is
the empirical (1 - a_D) quantile of the scores of the previous W days at the same hour, and a_D reacts
to realised misses:  a_{D+1} = a_D + gamma * (a* - miss rate of day D).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import QCOLS, QUANTILES, Config
from src.models.common import day_hour_matrix, enforce_non_crossing, frame


def conformalize(base: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return calibrated forecasts and the daily trace of adaptive miscoverage levels."""
    days = pd.DatetimeIndex(np.unique(base["delivery_date"].to_numpy()))
    scale = base["scale"].to_numpy()
    y = base["y"].to_numpy()
    di, hi = days.get_indexer(base["delivery_date"]), base["hour_local"].to_numpy()
    q = base[list(QCOLS)].to_numpy().copy()
    trace = pd.DataFrame(index=days)

    for j, tau in enumerate(QUANTILES):
        if tau == 0.5:
            continue
        sign = 1.0 if tau < 0.5 else -1.0
        target = min(tau, 1 - tau)
        scores = day_hour_matrix(base, sign * (q[:, j] - y) / scale, days)   # > 0 means a miss
        corr = np.zeros((len(days), 24))
        a = target
        levels = np.empty(len(days))
        for i in range(len(days)):
            levels[i] = a
            past = scores[max(0, i - cfg.conformal_window_days):i]
            if len(past) >= cfg.conformal_min_days:
                n = np.isfinite(past).sum(axis=0).min()
                level = min(1.0, (1 - a) * (1 + 1 / max(n, 1)))  # finite-sample correction
                corr[i] = np.nanquantile(past, level, axis=0, method="higher")
                # day i's outcome only influences day i+1 onwards
                today = scores[i]
                seen = np.isfinite(today)
                if seen.any():
                    miss = float((today[seen] > corr[i][seen]).mean())
                    a = float(np.clip(a + cfg.aci_gamma * (target - miss), 0.005, 0.5))
        trace[QCOLS[j]] = levels
        q[:, j] = q[:, j] - sign * corr[di, hi] * scale

    # Rearrangement, not clipping: clipping at the median would pile probability mass on one price.
    return frame(base, enforce_non_crossing(q), "lgbm_cqr"), trace
