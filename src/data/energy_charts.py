"""Fraunhofer ISE Energy-Charts API (no key): prices, generation, day-ahead forecasts."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.config import RAW_DIR, ZONES
from src.data.http import PacedClient, cached_fetch, year_chunks

BASE = "https://api.energy-charts.info"
# Published limit: 2 requests/minute (price burst 2, other endpoints burst 4).
_PRICE = PacedClient(min_interval_s=31)
_POWER = PacedClient(min_interval_s=31)
_FORECAST = PacedClient(min_interval_s=31)
FORECAST_TYPES = {"load": "fc_load", "solar": "fc_solar", "wind_onshore": "fc_wind_on",
                  "wind_offshore": "fc_wind_off"}
POWER_COLS = {"Nuclear": "ec_nuclear", "Load": "ec_load", "Solar": "ec_solar",
              "Wind onshore": "ec_wind_on"}


def parse_series(payload: dict, key: str) -> pd.Series:
    """v1 columnar JSON -> UTC-indexed float series at native resolution."""
    idx = pd.to_datetime(np.asarray(payload.get("unix_seconds") or [], dtype="int64"), unit="s", utc=True)
    vals = np.array([np.nan if v is None else v for v in (payload.get(key) or [])], dtype=float)
    s = pd.Series(vals, index=idx, dtype=float)
    return s[~s.index.duplicated(keep="last")].sort_index()


def fetch_prices(start: str, end: str, refresh: bool) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    for zone, col in ZONES.items():
        parts = []
        for a, b in year_chunks(start, end):
            path = RAW_DIR / "energy_charts" / f"price_{zone}_{a[:4]}.json"
            cached_fetch(_PRICE, f"{BASE}/price", {"bzn": zone, "start": a, "end": b}, path, b, refresh)
            parts.append(parse_series(json.loads(path.read_text()), "price"))
        s = pd.concat(parts)
        out[col] = s[~s.index.duplicated(keep="last")].sort_index()
    return out


def fetch_public_power(start: str, end: str, refresh: bool) -> pd.DataFrame:
    parts = []
    for a, b in year_chunks(start, end):
        path = RAW_DIR / "energy_charts" / f"public_power_fr_{a[:4]}.json"
        cached_fetch(_POWER, f"{BASE}/public_power", {"country": "fr", "start": a, "end": b}, path, b, refresh)
        payload = json.loads(path.read_text())
        cols = {}
        for item in payload.get("production_types", []):
            if item["name"] in POWER_COLS:
                cols[POWER_COLS[item["name"]]] = parse_series(
                    {"unix_seconds": payload["unix_seconds"], "v": item["data"]}, "v")
        parts.append(pd.DataFrame(cols))
    df = pd.concat(parts)
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_forecasts(start: str, end: str, refresh: bool) -> dict[str, pd.Series]:
    """Archived *day-ahead* forecasts (ENTSO-E 6.1.B load, 14.1.D wind/solar)."""
    out: dict[str, pd.Series] = {}
    for ptype, col in FORECAST_TYPES.items():
        parts = []
        for a, b in year_chunks(start, end):
            path = RAW_DIR / "energy_charts" / f"forecast_{ptype}_fr_{a[:4]}.json"
            params = {"country": "fr", "production_type": ptype, "forecast_type": "day-ahead",
                      "start": a, "end": b}
            cached_fetch(_FORECAST, f"{BASE}/public_power_forecast", params, path, b, refresh)
            parts.append(parse_series(json.loads(path.read_text()), "forecast_values"))
        s = pd.concat(parts)
        out[col] = s[~s.index.duplicated(keep="last")].sort_index()
    return out


def fetch_all(start: str, end: str, refresh: bool) -> tuple[dict[str, pd.Series], pd.DataFrame, dict[str, pd.Series]]:
    """Fetch the three endpoints in parallel; each has its own rate-limit bucket."""
    with ThreadPoolExecutor(3) as ex:
        p = ex.submit(fetch_prices, start, end, refresh)
        g = ex.submit(fetch_public_power, start, end, refresh)
        f = ex.submit(fetch_forecasts, start, end, refresh)
        return p.result(), g.result(), f.result()
