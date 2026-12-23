"""Synthetic French-like market used by the unit tests (the CLI and audit run on real data)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.config import CFG, Config
from src.data.timeutils import add_delivery_columns, hourly_index


def synthetic_hourly(start: str, end: str, seed: int = 1) -> pd.DataFrame:
    idx = hourly_index(start, end)
    rng = np.random.default_rng(seed)
    df = add_delivery_columns(pd.DataFrame(index=idx))
    h = df["hour_local"].to_numpy()
    day = df["delivery_date"].factorize()[0]
    level = 60 + np.cumsum(rng.normal(0, 4, day.max() + 1)) * 0.5
    noise = np.convolve(rng.normal(0, 6, len(idx) + 5), np.ones(6) / 2.5, "valid")
    solar = np.clip(np.sin((h - 6) / 13 * np.pi), 0, None) * 12000
    df["price_fr"] = level[day] + 25 * np.exp(-((h - 19) ** 2) / 6) - solar / 200 + noise
    for z, k in (("de_lu", 5), ("be", 2), ("es", -8)):
        df[f"price_{z}"] = df["price_fr"] + k + rng.normal(0, 4, len(idx))
    df["load"] = 50000 + 6000 * np.sin((h - 6) / 24 * 2 * np.pi) + rng.normal(0, 900, len(idx))
    df["nuclear"] = 40000 + rng.normal(0, 700, len(idx))
    df["wind"] = 6000 + rng.normal(0, 1500, len(idx))
    df["solar"] = solar
    for c, m in (("hydro", 7000), ("gas", 3000), ("pumping", -900), ("co2", 40)):
        df[c] = m * (1 + rng.normal(0, 0.1, len(idx)))
    for c, src in (("load_fc_j1", "load"), ("fc_load", "load"), ("fc_solar", "solar"), ("fc_wind_on", "wind")):
        df[c] = df[src] + rng.normal(0, 500, len(idx))
    df["fc_wind_off"] = 300.0
    return df


@pytest.fixture(scope="session")
def small_cfg() -> Config:
    params = {**CFG.lgbm_params, "n_estimators": 20, "num_leaves": 7}
    return dataclasses.replace(CFG, lgbm_params=params, lear_window_days=120, lgbm_window_days=120, n_jobs=2,
                               test_start="2025-08-01", walk_start="2025-08-20")


@pytest.fixture(scope="session")
def hourly() -> pd.DataFrame:
    return synthetic_hourly("2025-04-01", "2025-11-05")
