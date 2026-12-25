"""Tomorrow's forecast and schedules, from the same code path as the backtest.

The repository ships a compact history (``app/data/history.parquet``) and the raw out-of-sample LightGBM
quantiles made so far (``app/data/lgbm_history.parquet``). A run downloads only what is newer, walks the
model forward on the same weekly blocks, recalibrates, and solves the dispatch for day D. Running it for a
past day gives exactly the backtest's forecast (``tests/test_app_live.py``).
"""
from __future__ import annotations

import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date

import numpy as np
import pandas as pd

from app.api.ledger import Lock
from app.api.settings import BUNDLE_DIR
from src.config import CFG, QCOLS, ZONES, Config
from src.data import odre, smard
from src.data.build import FC_COLS, GRID_COLS, build_hourly
from src.data.energy_charts import BASE, FORECAST_TYPES, parse_series
from src.data.http import FetchError, PacedClient
from src.data.timeutils import add_delivery_columns, hours_in_day, hourly_index
from src.features.panel import build_panel
from src.models import conformal, lgbm
from src.models.common import make_blocks
from src.models.scenarios import ScenarioGenerator, prob_below
from src.optimization.backtest import tou_profile
from src.optimization.battery import Dispatcher, Schedule

log = logging.getLogger(__name__)
HISTORY = BUNDLE_DIR / "history.parquet"
LGBM_HISTORY = BUNDLE_DIR / "lgbm_history.parquet"
OVERLAP_DAYS = 3
PATIENCE = 4  # tries per request before Energy-Charts counts as down, about 2 minutes
DAY = pd.Timedelta(days=1)


class DataNotReady(RuntimeError):
    """An input the forecast cannot do without is not published yet."""


# --- data ------------------------------------------------------------------------------------------

def _energy_charts(client: PacedClient, path: str, key: str, **params: str) -> pd.Series:
    return parse_series(json.loads(client.get(f"{BASE}/{path}", params)), key)


def fetch_prices(start: pd.Timestamp, end: pd.Timestamp, zones: tuple[str, ...] = tuple(ZONES)) -> dict[str, pd.Series]:
    """Auction prices from Energy-Charts, or from SMARD once Energy-Charts fails. SMARD has no Spanish price."""
    client = PacedClient(min_interval_s=31, max_retries=PATIENCE)
    span = {"start": f"{start:%Y-%m-%d}", "end": f"{end:%Y-%m-%d}"}
    out: dict[str, pd.Series] = {}
    try:
        for z in zones:
            out[ZONES[z]] = _energy_charts(client, "price", "price", bzn=z, **span)
    except FetchError as exc:
        log.warning("Energy-Charts is down, prices come from SMARD: %s", exc)
        backup = PacedClient(min_interval_s=1)
        out |= {ZONES[z]: smard.fetch_price(backup, z, start, end)
                for z in zones if ZONES[z] not in out and z in smard.FILTERS}
    return out


def _fetch_forecasts(start: pd.Timestamp, end: pd.Timestamp) -> dict[str, pd.Series]:
    """Day-ahead load, wind and solar forecasts. Optional: what Energy-Charts cannot deliver stays missing."""
    client = PacedClient(min_interval_s=31, max_retries=PATIENCE)
    span = {"country": "fr", "forecast_type": "day-ahead", "start": f"{start:%Y-%m-%d}", "end": f"{end:%Y-%m-%d}"}
    out = {col: pd.Series(dtype=float) for col in FORECAST_TYPES.values()}
    try:
        for kind, col in FORECAST_TYPES.items():
            out[col] = _energy_charts(client, "public_power_forecast", "forecast_values", production_type=kind, **span)
    except FetchError as exc:
        log.warning("Energy-Charts is down, wind and solar forecasts are missing: %s", exc)
    return out


def _fetch_grid(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """RTE eCO2mix: consolidated rows where they exist, the real-time feed otherwise."""
    client = PacedClient(min_interval_s=1)
    where = f"date_heure >= date'{start - DAY:%Y-%m-%d}' and date_heure < date'{end + 2 * DAY:%Y-%m-%d}'"
    frames = []
    for dataset, source in ((odre.CONS_DEF, "cons-def"), (odre.REALTIME, "tr")):
        raw = client.get(f"{odre.BASE}/{dataset}/exports/csv", {"where": where, "timezone": "UTC", "delimiter": ";"})
        frames.append(odre.parse_csv(raw).assign(source=source) if raw.strip() else None)
    cons, live = frames
    if cons is None or cons["load"].notna().sum() == 0:
        return live
    done = cons.index[cons["load"].notna()].floor("h").unique()
    return pd.concat([cons[cons.index.floor("h").isin(done)], live[~live.index.floor("h").isin(done)]]).sort_index()


def refresh(history: pd.DataFrame, last_day: pd.Timestamp) -> pd.DataFrame:
    """Append everything published since the shipped history, up to delivery day ``last_day``."""
    start = history["delivery_date"].max() - OVERLAP_DAYS * DAY
    with ThreadPoolExecutor(3) as pool:
        prices = pool.submit(fetch_prices, start, last_day)
        forecasts = pool.submit(_fetch_forecasts, start, last_day)
        grid = pool.submit(_fetch_grid, start, last_day)
        no_power = pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))
        new = build_hourly(prices.result(), grid.result(), forecasts.result(), no_power, f"{start:%Y-%m-%d}",
                           f"{last_day:%Y-%m-%d}")
    columns = [*ZONES.values(), *GRID_COLS, *FC_COLS]
    index = hourly_index(history["delivery_date"].min(), last_day)
    merged = new.reindex(index=index, columns=columns).astype(float).combine_first(history[columns].reindex(index))
    late = merged.index > history.index.max()   # the shipped history stays as the backtest saw it
    merged.loc[late, "fc_load"] = merged.loc[late, "fc_load"].fillna(merged.loc[late, "load_fc_j1"])   # RTE's own feed
    return add_delivery_columns(merged[columns])


def visible_at_gate(hourly: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Blank everything that is not public at 11:00 on D-1, whatever the download contained."""
    out = hourly[hourly["delivery_date"] < day].copy()
    out.loc[out["delivery_date"] >= day - DAY, GRID_COLS] = np.nan
    return out


def input_notes(hourly: pd.DataFrame, day: pd.Timestamp) -> dict[str, object]:
    """Which inputs were there at lock time. A missing D-1 price is fatal; the rest is reported."""
    n = hours_in_day(day - DAY)
    eve, eve2 = hourly[hourly["delivery_date"] == day - DAY], hourly[hourly["delivery_date"] == day - 2 * DAY]
    if eve["price_fr"].notna().sum() < n:
        raise DataNotReady(f"FR prices for {day - DAY:%Y-%m-%d} are incomplete ({eve['price_fr'].notna().sum()}/{n} h)")
    checks = {**{c: eve for c in (*ZONES.values(), "fc_load", "fc_solar", "fc_wind_on")},
              **{c: eve2 for c in ("load", "nuclear", "wind", "solar", "co2")}}
    missing = {c: int(df[c].isna().sum()) for c, df in checks.items() if df[c].isna().any()}
    return {"last_price_day": f"{day - DAY:%Y-%m-%d}", "last_grid_day": f"{day - 2 * DAY:%Y-%m-%d}",
            "missing_hours": missing}


# --- forecast ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Outlook:
    """Calibrated forecast of one delivery day and the schedules built on it."""

    day: pd.Timestamp
    forecast: pd.DataFrame
    p_negative: np.ndarray
    scenarios: np.ndarray
    lp: Schedule
    cvar: Schedule
    tou: Schedule


def calibrated(hourly: pd.DataFrame, base: pd.DataFrame, day: pd.Timestamp, cfg: Config) -> pd.DataFrame:
    """Conformal LightGBM forecasts up to ``day``, fitting only the days that ``base`` does not hold yet."""
    base = base[base["delivery_date"] < day]
    done = base["delivery_date"].max()
    if done < day:
        block = next(b for b in make_blocks(cfg.walk_start, day, cfg.refit_every_days) if b.last > done)
        new = lgbm.forecast(build_panel(hourly, cfg, last_day=day), block.first, day, cfg)
        base = pd.concat([base, new[new["delivery_date"] > done]])
    return conformal.conformalize(base, cfg)[0]


def outlook(hourly: pd.DataFrame, base: pd.DataFrame, day: pd.Timestamp, cfg: Config = CFG) -> Outlook:
    fc = calibrated(visible_at_gate(hourly, day), base, day, cfg)
    generator = ScenarioGenerator(fc, cfg)
    today = fc[fc["delivery_date"] == day]
    q = today[list(QCOLS)].to_numpy()
    if len(today) != hours_in_day(day) or not np.isfinite(q).all():
        raise DataNotReady(f"the forecast for {day:%Y-%m-%d} is incomplete")
    scenarios = generator.sample(day)
    lp = Dispatcher(cfg.battery)
    cvar = Dispatcher(cfg.battery, cfg.n_scenarios, cfg.risk_lambda, cfg.cvar_alpha)
    profile = tou_profile(hourly, cfg)[today["hour_local"].to_numpy()]
    return Outlook(day, today, prob_below(q, 0.0, generator.tails(day)[0]), scenarios,
                   lp.solve(q[:, 2]), cvar.solve(scenarios.mean(axis=0), scenarios), lp.solve(profile))


# --- ledger row ------------------------------------------------------------------------------------------

def model_version(cfg: Config = CFG) -> str:
    """Name plus a fingerprint of every hyperparameter, so a silent change cannot go unnoticed."""
    settings = json.dumps({k: v for k, v in asdict(cfg).items() if k != "n_jobs"}, sort_keys=True)
    return f"lgbm-cqr-{cfg.feature_set}-v1+{hashlib.sha256(settings.encode()).hexdigest()[:8]}"


def schedule_json(s: Schedule) -> dict[str, list[float]]:
    return {"charge": s.charge.round(4).tolist(), "discharge": s.discharge.round(4).tolist(),
            "soc": s.soc.round(4).tolist()}


def to_lock(o: Outlook, notes: dict[str, object], cfg: Config = CFG) -> Lock:
    hours = [{"utc": t.strftime("%Y-%m-%dT%H:%MZ"), "hour_local": int(r.hour_local),
              **{c: round(float(getattr(r, c)), 3) for c in QCOLS}, "p_negative": round(float(p), 4)}
             for t, r, p in zip(o.forecast.index, o.forecast.itertuples(), o.p_negative)]
    battery = {**asdict(cfg.battery), "risk_lambda": cfg.risk_lambda, "cvar_alpha": cfg.cvar_alpha}
    return Lock(date.fromisoformat(f"{o.day:%Y-%m-%d}"), model_version(cfg), battery, hours, schedule_json(o.lp),
                schedule_json(o.cvar), schedule_json(o.tou), o.scenarios.round(2).tolist(), dict(notes))


def load_history() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_parquet(HISTORY), pd.read_parquet(LGBM_HISTORY)
