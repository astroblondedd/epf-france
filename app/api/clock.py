"""Auction clock: gate closure, price publication, and the delivery day being traded."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from src.config import TZ

PARIS = ZoneInfo(TZ)
GATE_CLOSURE = time(12, 0)
PRICES_PUBLISHED = time(13, 30)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _day_before(delivery: date, at: time) -> datetime:
    return datetime.combine(delivery - timedelta(days=1), at, PARIS).astimezone(timezone.utc)


def gate_closure(delivery: date) -> datetime:
    """12:00 Europe/Paris on D-1, as a UTC instant."""
    return _day_before(delivery, GATE_CLOSURE)


def grading_opens(delivery: date) -> datetime:
    """13:30 Europe/Paris on D-1, as a UTC instant."""
    return _day_before(delivery, PRICES_PUBLISHED)


def next_delivery_day(now: datetime) -> date:
    """The first delivery day whose auction is still open."""
    tomorrow = now.astimezone(PARIS).date() + timedelta(days=1)
    return tomorrow if now < gate_closure(tomorrow) else tomorrow + timedelta(days=1)


def day_hours(delivery: date) -> list[datetime]:
    """UTC start of every delivery hour: 23, 24 or 25 of them."""
    start = datetime.combine(delivery, time(0), PARIS).astimezone(timezone.utc)
    end = datetime.combine(delivery + timedelta(days=1), time(0), PARIS).astimezone(timezone.utc)
    return [start + timedelta(hours=k) for k in range(int((end - start) / timedelta(hours=1)))]
