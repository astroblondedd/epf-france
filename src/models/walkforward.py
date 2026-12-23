"""Run the four forecasting models over one common walk-forward window."""
from __future__ import annotations

import logging
import time

import pandas as pd

from src.config import Config
from src.models import conformal, lear, lgbm, naive

log = logging.getLogger(__name__)
MODELS = ("naive", "lear", "lgbm", "lgbm_cqr")


def run(panel: pd.DataFrame, cfg: Config, start: str | None = None, end: str | None = None,
        models: tuple[str, ...] = MODELS) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Forecast every delivery day in [start, end]; returns {model: frame} and the ACI trace."""
    start = start or cfg.walk_start
    end = end or panel["delivery_date"].max().strftime("%Y-%m-%d")
    out: dict[str, pd.DataFrame] = {}
    trace = pd.DataFrame()
    for name, fn in (("naive", naive.forecast), ("lear", lear.forecast), ("lgbm", lgbm.forecast)):
        if name in models or (name == "lgbm" and "lgbm_cqr" in models):
            t = time.time()
            out[name] = fn(panel, start, end, cfg)
            log.info("%s: %d hours in %.0fs", name, len(out[name]), time.time() - t)
    if "lgbm_cqr" in models:
        out["lgbm_cqr"], trace = conformal.conformalize(out["lgbm"], cfg)
    return out, trace
