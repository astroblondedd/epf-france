"""Correlated 24-hour price paths: Gaussian copula on past errors + calibrated marginals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from src.config import QCOLS, QUANTILES, Config
from src.models.common import day_hour_matrix

_Q = np.array(QUANTILES)


def quantile_function(q: np.ndarray, u: np.ndarray, tail_lo: float, tail_hi: float) -> np.ndarray:
    """Marginal inverse CDF. ``q`` is (H, 5), ``u`` is (S, H); returns (S, H).

    Linear between the five knots; exponential tails beyond q10/q90 whose mean excess is ``tail``
    times the 80% interval width.
    """
    out = np.empty_like(u)
    width = np.maximum(q[:, 4] - q[:, 0], 1e-6)
    for h in range(q.shape[0]):
        out[:, h] = np.interp(u[:, h], _Q, q[h])
    lo, hi = u < _Q[0], u > _Q[-1]
    out = np.where(lo, q[:, 0] + tail_lo * width * np.log(np.where(lo, u, 1.0) / _Q[0]), out)
    return np.where(hi, q[:, 4] - tail_hi * width * np.log((1 - np.where(hi, u, 0.0)) / (1 - _Q[-1])), out)


def prob_below(q: np.ndarray, x: float, tail: float) -> np.ndarray:
    """P(price < x) for each row of quantiles, under the same marginal model."""
    width = np.maximum(q[:, 4] - q[:, 0], 1e-6)
    knots = q + np.arange(5) * 1e-9  # np.interp needs increasing abscissae
    p = np.array([np.interp(x, row, _Q) for row in knots])
    p = np.where(x < q[:, 0], _Q[0] * np.exp(np.minimum(x - q[:, 0], 0) / (tail * width)), p)
    return np.where(x > q[:, 4], 1 - (1 - _Q[-1]) * np.exp(-np.maximum(x - q[:, 4], 0) / (tail * width)), p)


def _normal_scores(err: np.ndarray) -> np.ndarray:
    r = np.column_stack([rankdata(err[:, h]) for h in range(err.shape[1])])
    return norm.ppf(r / (len(err) + 1))


class ScenarioGenerator:
    """For day D, uses only forecast errors of days before D."""

    def __init__(self, fc: pd.DataFrame, cfg: Config):
        self.cfg = cfg
        self.days = pd.DatetimeIndex(np.unique(fc["delivery_date"].to_numpy()))
        y, q = fc["y"].to_numpy(), fc[list(QCOLS)].to_numpy()
        width = np.maximum(q[:, 4] - q[:, 0], 1e-6)
        self._err = day_hour_matrix(fc, y - q[:, 2], self.days)
        self._lo = day_hour_matrix(fc, np.where(y < q[:, 0], (q[:, 0] - y) / width, np.nan), self.days)
        self._hi = day_hour_matrix(fc, np.where(y > q[:, 4], (y - q[:, 4]) / width, np.nan), self.days)
        self._groups = {d: g for d, g in fc.groupby("delivery_date")}

    def _window(self, a: np.ndarray, i: int) -> np.ndarray:
        return a[max(0, i - self.cfg.copula_window_days):i]

    def tails(self, day: pd.Timestamp) -> tuple[float, float]:
        i = self.days.get_loc(day)
        out = []
        for a in (self._lo, self._hi):
            v = self._window(a, i)
            v = v[np.isfinite(v)]
            out.append(float(np.clip(v.mean(), 0.05, 1.5)) if v.size >= 50 else self.cfg.tail_default)
        return out[0], out[1]

    def correlation(self, day: pd.Timestamp) -> np.ndarray:
        """Normal-score (Gaussian rank) correlation of past 24h error vectors, shrunk to identity."""
        e = self._window(self._err, self.days.get_loc(day))
        # The skipped spring hour is the only structural gap: use its neighbour.
        e = np.where(np.isfinite(e), e, np.roll(e, 1, axis=1))
        e = e[np.isfinite(e).all(axis=1)]
        if len(e) < 30:
            lag = np.abs(np.subtract.outer(np.arange(24), np.arange(24)))
            return 0.9**lag
        c = np.corrcoef(_normal_scores(e), rowvar=False)
        s = self.cfg.copula_shrinkage
        return (1 - s) * c + s * np.eye(24)

    def sample(self, day: pd.Timestamp) -> np.ndarray:
        """(n_scenarios, n_hours) paths over the real 23/24/25 hours of ``day``."""
        g = self._groups[day]
        n = self.cfg.n_scenarios
        rng = np.random.default_rng([self.cfg.seed, int(day.strftime("%Y%m%d"))])
        half = rng.standard_normal((n // 2 + n % 2, 24))
        z = np.vstack([half, -half])[:n] @ np.linalg.cholesky(self.correlation(day)).T  # antithetic
        u = np.clip(norm.cdf(z), 1e-4, 1 - 1e-4)[:, g["hour_local"].to_numpy()]
        return quantile_function(g[list(QCOLS)].to_numpy(), u, *self.tails(day))
