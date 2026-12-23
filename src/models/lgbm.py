"""LightGBM quantile regression, one booster per quantile, pooled over hours."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.config import QUANTILES, Config
from src.features.panel import feature_columns
from src.models.common import enforce_non_crossing, frame, from_z, make_blocks, target_z, test_slice, train_slice


def _fit_one(Xtr: np.ndarray, z: np.ndarray, Xte: np.ndarray, q: float, cfg: Config) -> np.ndarray:
    m = lgb.LGBMRegressor(objective="quantile", alpha=q, random_state=cfg.seed, n_jobs=1, verbose=-1,
                          deterministic=True, force_row_wise=True, **cfg.lgbm_params)
    return m.fit(Xtr, z).booster_.predict(Xte, num_threads=1)


def forecast(panel: pd.DataFrame, start: str, end: str, cfg: Config) -> pd.DataFrame:
    """Quantiles are equivariant under increasing maps, so fitting on asinh(z) is valid for prices."""
    cols = feature_columns(panel)
    tests, tasks = [], []
    for b in make_blocks(start, end, cfg.refit_every_days):
        tr, te = train_slice(panel, b, cfg.lgbm_window_days), test_slice(panel, b)
        tests.append(te)
        Xtr, Xte, z = tr[cols].to_numpy(np.float32), te[cols].to_numpy(np.float32), target_z(tr)
        tasks += [(Xtr, z, Xte, q) for q in QUANTILES]
    preds = Parallel(n_jobs=cfg.n_jobs)(delayed(_fit_one)(*t, cfg) for t in tasks)
    k = len(QUANTILES)
    q = np.concatenate([np.column_stack(preds[i * k:(i + 1) * k]) for i in range(len(tests))])
    df = pd.concat(tests)
    return frame(df, enforce_non_crossing(from_z(q, df)), "lgbm")
