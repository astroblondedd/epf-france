"""LEAR: one L1-regularised linear model per local hour on asinh-standardised prices."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoLarsIC

from src.config import Config
from src.features.panel import feature_columns
from src.models.common import Block, frame, from_z, make_blocks, residual_quantiles, target_z, test_slice, train_slice

# constant within an hourly model
_DROP = ("cal_hour", "cal_hour_sin", "cal_hour_cos")


def _fit_block(tr: pd.DataFrame, te: pd.DataFrame, cols: list[str], cfg: Config) -> pd.Series:
    out = pd.Series(np.nan, index=te.index)
    z = target_z(tr)
    Xtr, Xte = tr[cols].to_numpy(), te[cols].to_numpy()
    htr, hte = tr["hour_local"].to_numpy(), te["hour_local"].to_numpy()
    for h in np.unique(hte):
        a, b = Xtr[htr == h], Xte[hte == h]
        ok = np.isfinite(a).mean(axis=0) > 0.5
        a, b = a[:, ok], b[:, ok]
        med = np.nanmedian(a, axis=0)
        a, b = np.where(np.isfinite(a), a, med), np.where(np.isfinite(b), b, med)
        mu, sd = a.mean(axis=0), a.std(axis=0)
        keep = sd > 1e-9
        a, b = (a[:, keep] - mu[keep]) / sd[keep], (b[:, keep] - mu[keep]) / sd[keep]
        b = np.clip(b, -8, 8)  # guard against regressor values far outside the training range
        y = z[htr == h]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            # AIC picks the penalty along the LARS path, using the training window only.
            m = LassoLarsIC(criterion="aic", max_iter=cfg.lear_max_iter).fit(a, y)
        out[te.index[hte == h]] = m.predict(b)
    return out


def point_forecast(panel: pd.DataFrame, blocks: list[Block], cfg: Config) -> pd.DataFrame:
    cols = [c for c in feature_columns(panel) if c not in _DROP]
    jobs = [(train_slice(panel, b, cfg.lear_window_days), test_slice(panel, b)) for b in blocks]
    res = Parallel(n_jobs=cfg.n_jobs)(delayed(_fit_block)(tr, te, cols, cfg) for tr, te in jobs)
    z = pd.concat(res)
    df = panel.loc[z.index]
    return df.assign(point=from_z(z.to_numpy(), df))


def forecast(panel: pd.DataFrame, start: str, end: str, cfg: Config) -> pd.DataFrame:
    df = point_forecast(panel, make_blocks(start, end, cfg.refit_every_days), cfg)
    return frame(df, residual_quantiles(df, df["point"].to_numpy(), cfg), "lear")
