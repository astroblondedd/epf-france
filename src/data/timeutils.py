"""UTC <-> Europe/Paris delivery-day helpers (DST-safe)."""
from __future__ import annotations

import pandas as pd

from src.config import TZ


def day_bounds_utc(day: str | pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """UTC start (inclusive) and end (exclusive) of a Paris delivery day."""
    d = pd.Timestamp(day).tz_localize(None).normalize()
    start = d.tz_localize(TZ)
    end = (d + pd.Timedelta(days=1)).tz_localize(TZ)
    return start.tz_convert("UTC"), end.tz_convert("UTC")


def hours_in_day(day: str | pd.Timestamp) -> int:
    start, end = day_bounds_utc(day)
    return int((end - start) / pd.Timedelta(hours=1))


def hourly_index(start_day: str | pd.Timestamp, end_day: str | pd.Timestamp) -> pd.DatetimeIndex:
    """Every UTC hour belonging to delivery days start_day..end_day, both inclusive."""
    s, _ = day_bounds_utc(start_day)
    _, e = day_bounds_utc(end_day)
    return pd.date_range(s, e, freq="h", inclusive="left", name="utc")


def add_delivery_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Attach delivery_date (tz-naive Paris midnight), hour_local (0-23) and hour_idx (0..22/23/24)."""
    out = df.copy()
    local = out.index.tz_convert(TZ)
    out["delivery_date"] = local.tz_localize(None).normalize()
    out["hour_local"] = local.hour
    out["hour_idx"] = out.groupby("delivery_date").cumcount()
    return out
