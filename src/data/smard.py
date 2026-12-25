"""SMARD.de (Bundesnetzagentur, CC BY 4.0, no key): the same auction prices, as a backup source.

Over 2,233 hours up to 22 Dec 2026 its hourly means equal those of Energy-Charts exactly in all three zones.
Spain is not published there.
"""
from __future__ import annotations

import json

import pandas as pd

from src.data.http import PacedClient

BASE = "https://www.smard.de/app/chart_data"
FILTERS = {"FR": 254, "DE-LU": 4169, "BE": 4996}


def fetch_price(client: PacedClient, zone: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Quarter-hour prices that cover delivery days ``start`` to ``end``. The site serves one file per week."""
    f = FILTERS[zone]
    lo, hi = (int(t.tz_localize("Europe/Paris").timestamp() * 1000) for t in (start, end + pd.Timedelta(days=1)))
    weeks = json.loads(client.get(f"{BASE}/{f}/DE/index_quarterhour.json", {}))["timestamps"]
    first = max((w for w in weeks if w <= lo), default=lo)
    points: list[list[float | None]] = []
    for week in (w for w in weeks if first <= w < hi):
        points += json.loads(client.get(f"{BASE}/{f}/DE/{f}_DE_quarterhour_{week}.json", {}))["series"]
    kept = {pd.Timestamp(t, unit="ms", tz="UTC"): v for t, v in points if lo <= t < hi}
    return pd.Series(kept, dtype=float).sort_index()
