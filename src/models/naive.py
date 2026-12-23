"""Seasonal naive: D-1 for Tuesday-Friday, D-7 for Saturday, Sunday and Monday."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config
from src.models.common import frame, residual_quantiles


def forecast(panel: pd.DataFrame, start: str, end: str, cfg: Config) -> pd.DataFrame:
    df = panel[(panel["delivery_date"] >= pd.Timestamp(start)) & (panel["delivery_date"] <= pd.Timestamp(end))]
    loc, scale = df["loc"].to_numpy(), df["scale"].to_numpy()
    d1 = loc + scale * np.sinh(df["p_d1_h"].to_numpy())   # exact inverse of the feature transform
    d7 = loc + scale * np.sinh(df["p_d7_h"].to_numpy())
    use_d1 = df["delivery_date"].dt.day_of_week.isin([1, 2, 3, 4]).to_numpy()
    point = np.where(use_d1, d1, d7)
    return frame(df, residual_quantiles(df, point, cfg), "naive")
