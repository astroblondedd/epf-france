"""Shared walk-forward scaffolding."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import QCOLS, Config


@dataclass(frozen=True)
class Block:
    """Model fitted on delivery days < ``first``; used for ``first``..``last``."""

    first: pd.Timestamp
    last: pd.Timestamp


def make_blocks(start: str | pd.Timestamp, end: str | pd.Timestamp, step: int) -> list[Block]:
    out, d, end = [], pd.Timestamp(start), pd.Timestamp(end)
    while d <= end:
        out.append(Block(d, min(d + pd.Timedelta(days=step - 1), end)))
        d += pd.Timedelta(days=step)
    return out


def train_slice(panel: pd.DataFrame, block: Block, window_days: int) -> pd.DataFrame:
    """Labelled rows strictly before the block: day first-1 cleared on first-2, so it is known."""
    lo = block.first - pd.Timedelta(days=window_days)
    d = panel["delivery_date"]
    tr = panel[(d >= lo) & (d < block.first)]
    return tr[tr["y"].notna() & tr["loc"].notna()]


def test_slice(panel: pd.DataFrame, block: Block) -> pd.DataFrame:
    d = panel["delivery_date"]
    return panel[(d >= block.first) & (d <= block.last)]


def target_z(df: pd.DataFrame) -> np.ndarray:
    return np.arcsinh((df["y"].to_numpy() - df["loc"].to_numpy()) / df["scale"].to_numpy())


def from_z(z: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """Inverse asinh. |z| is capped at 6 (about 200 scales) so extrapolation cannot explode."""
    z = np.clip(z, -6.0, 6.0)
    if z.ndim == 1:
        return df["loc"].to_numpy() + df["scale"].to_numpy() * np.sinh(z)
    return df["loc"].to_numpy()[:, None] + df["scale"].to_numpy()[:, None] * np.sinh(z)


def enforce_non_crossing(q: np.ndarray) -> np.ndarray:
    """Monotone rearrangement (Chernozhukov et al. 2010): sort along the quantile axis."""
    return np.sort(q, axis=1)


def frame(panel: pd.DataFrame, q: np.ndarray, name: str) -> pd.DataFrame:
    """Standard forecast frame aligned on the panel's UTC hours."""
    out = panel[["delivery_date", "hour_local", "hour_idx", "scale", "y"]].copy()
    out[list(QCOLS)] = q
    out["model"] = name
    return out


def day_hour_matrix(df: pd.DataFrame, values: np.ndarray, days: pd.DatetimeIndex) -> np.ndarray:
    """Days x 24 local hours, averaging the repeated autumn hour; absent hours are NaN."""
    s = pd.DataFrame({"d": df["delivery_date"].to_numpy(), "h": df["hour_local"].to_numpy(), "v": values})
    m = s.pivot_table(index="d", columns="h", values="v", aggfunc="mean", dropna=False)
    return m.reindex(index=days, columns=range(24)).to_numpy(dtype=float)


def residual_quantiles(df: pd.DataFrame, point: np.ndarray, cfg: Config) -> np.ndarray:
    """point + empirical per-hour quantiles of the last W days of out-of-sample residuals (days < D)."""
    from src.config import QUANTILES

    days = pd.DatetimeIndex(np.unique(df["delivery_date"].to_numpy()))
    res = day_hour_matrix(df, df["y"].to_numpy() - point, days)
    w = cfg.residual_window_days
    shift = np.full((len(days), 24, len(QUANTILES)), np.nan)
    for i in range(len(days)):
        past = res[max(0, i - w):i]
        if len(past) >= 7:
            shift[i] = np.nanquantile(past, QUANTILES, axis=0).T
    di = days.get_indexer(df["delivery_date"])
    return point[:, None] + shift[di, df["hour_local"].to_numpy()]
