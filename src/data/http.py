"""Polite HTTP client: per-endpoint pacing, Retry-After support, on-disk raw cache."""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)
NO_CONTENT = b"{}"  # cached for periods the publisher does not cover; shows up as missing in the audit
HEADERS = {"User-Agent": "python-requests (day-ahead research script)"}


class FetchError(RuntimeError):
    """Raised when a source keeps failing after all retries."""


@dataclass
class PacedClient:
    """GET with a minimum spacing between calls and bounded retries."""

    min_interval_s: float
    max_retries: int = 8
    timeout_s: float = 60.0  # healthy responses take a few seconds; stalled ones are retried
    _last: float = field(default=0.0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def get(self, url: str, params: dict[str, str]) -> bytes:
        last_error = "no attempt made"
        for attempt in range(self.max_retries):
            with self._lock:
                wait = self._last + self.min_interval_s - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
            try:
                r = requests.get(url, params=params, headers=HEADERS, timeout=self.timeout_s)
            except (requests.ConnectionError, requests.Timeout) as exc:
                if "403" in str(exc):  # proxy policy denial: retrying cannot help
                    raise FetchError(f"{url}: {exc}") from exc
                last_error = str(exc)
                log.info("retrying %s: %s", params, type(exc).__name__)
                time.sleep(min(60, 2 ** attempt))
                continue
            if r.status_code == 200:
                return r.content
            last_error = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code == 404 and "no content" in r.text.lower():
                log.info("the publisher has no data for %s", params)
                return NO_CONTENT
            log.info("HTTP %d for %s", r.status_code, params)
            if r.status_code == 429 or r.status_code >= 500:
                retry_after = r.headers.get("Retry-After", "")
                time.sleep(float(retry_after) if retry_after.isdigit() else min(90, 5 * 2 ** attempt))
                continue
            break  # other 4xx: the request itself is wrong
        raise FetchError(f"{url} {params}: {last_error}")


def year_chunks(start: str, end: str) -> list[tuple[str, str]]:
    """Split [start, end] (inclusive days) into calendar-year chunks."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    for y in range(s.year, e.year + 1):
        a = max(s, pd.Timestamp(year=y, month=1, day=1))
        b = min(e, pd.Timestamp(year=y, month=12, day=31))
        out.append((a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")))
    return out


def cached_fetch(client: PacedClient, url: str, params: dict[str, str], path: Path,
                 covers_until: str, refresh: bool) -> Path:
    """Return the cached raw file, fetching it when absent or stale.

    A sidecar ``.meta.json`` records the last day covered. A chunk is re-fetched when it does not
    reach ``covers_until``, or when ``refresh`` is set and it was downloaded less than 45 days after
    the end of its period (recent data can still be revised by the publisher).
    """
    meta_path = path.with_name(path.name + ".meta.json")
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        long_enough = meta["covers_until"] >= covers_until
        fetched = pd.Timestamp(meta["fetched_at"]).tz_localize(None)
        settled = fetched >= pd.Timestamp(meta["covers_until"]) + pd.Timedelta(days=45)
        if long_enough and (settled or not refresh):
            return path
    content = client.get(url, params)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    meta_path.write_text(json.dumps({
        "url": url, "params": params, "covers_until": covers_until,
        "fetched_at": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
    }, indent=1))
    return path
