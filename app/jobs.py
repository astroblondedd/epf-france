"""Daily jobs, run by GitHub Actions: ``python -m app.jobs lock`` and ``python -m app.jobs grade``.

Both are safe to repeat. The first successful lock stands; later runs see it and stop. The gate-closure and
publication deadlines are enforced again by the database (``app/api/ledger.py``).
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date, datetime, time

import numpy as np
import pandas as pd

from app import live
from app.api.clock import PARIS, gate_closure, grading_opens, next_delivery_day, utc_now
from app.api.database import Database
from app.api.ledger import Ledger, Lock
from app.api.settings import database_target
from src.config import QCOLS, Battery
from src.data.build import hourly_price
from src.data.timeutils import hourly_index
from src.eval.metrics import pinball
from src.optimization.battery import Dispatcher
from src.optimization.settlement import Schedule, settle

log = logging.getLogger("jobs")
LAST_CALL = time(10)   # Paris time; before it, a lock with missing RTE measurements waits for the next run
BATTERY_FIELDS = tuple(Battery.__dataclass_fields__)


def report(line: str) -> None:
    """Print, and add to the public run summary when running on GitHub."""
    print(line)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n\n")


def prepare(day: date) -> Lock:
    """Download the latest data and build the ledger row for ``day``."""
    stamp = pd.Timestamp(day)
    history, base = live.load_history()
    hourly = live.refresh(history, stamp - live.DAY)
    notes = live.input_notes(hourly, stamp)
    if notes["missing_hours"]:
        log.warning("inputs with missing hours: %s", notes["missing_hours"])
    return live.to_lock(live.outlook(hourly, base, stamp), notes)


def lock(ledger: Ledger, now: datetime | None = None) -> int:
    """Lock tomorrow's forecast. Exit code 1 if tomorrow's auction closed without one."""
    now = now or utc_now()
    tomorrow = now.astimezone(PARIS).date() + pd.Timedelta(days=1).to_pytimedelta()
    if ledger.is_locked(tomorrow):
        report(f"Delivery day {tomorrow} is already locked. The first forecast stands.")
        return 0
    if next_delivery_day(now) != tomorrow:
        report(f"Too late: the auction for {tomorrow} closed at {gate_closure(tomorrow).astimezone(PARIS):%H:%M} "
               "Paris time. This day stays unlocked.")
        return 1
    row = prepare(tomorrow)
    missing = {c: n for c, n in row.data_notes["missing_hours"].items() if c in live.GRID_COLS}
    if missing and now.astimezone(PARIS).time() < LAST_CALL:
        report(f"Not locked yet: RTE's measurements still have missing hours {missing}. The next run will try again.")
        return 0
    digest = ledger.lock(row)
    stored = ledger.day(tomorrow)
    report(f"Locked {tomorrow} at {stored['locked_at']} with {row.model_version}. SHA-256 `{digest}`")
    return 0


def score(row: dict, actual: np.ndarray) -> tuple[Schedule, dict[str, float]]:
    """Metrics of one locked day on actual clearing prices, and the oracle's schedule."""
    q = np.array([[h[c] for c in QCOLS] for h in row["forecast"]])
    bat = Battery(**{f: row["battery"][f] for f in BATTERY_FIELDS})
    oracle = Dispatcher(bat).solve(actual)
    plans = {k: Schedule(*(np.array(row[f"schedule_{k}"][part]) for part in ("charge", "discharge", "soc")))
             for k in ("lp", "cvar", "tou")} | {"oracle": oracle}
    inside = (actual >= q[:, 0]) & (actual <= q[:, 4])
    loss = float(pinball(actual, q).mean())
    return oracle, {"n_hours": len(actual), "hours_covered": int(inside.sum()),
                    "mae": float(np.abs(actual - q[:, 2]).mean()), "pinball": loss, "crps": 2 * loss,
                    "coverage_80": float(inside.mean()),
                    **{f"pnl_{k}": settle(p, actual, bat).pnl_eur for k, p in plans.items()}}


def grade(ledger: Ledger, now: datetime | None = None, fetch=live.fetch_prices) -> int:
    """Grade every locked day whose prices are complete. Exit code 1 if an overdue day has none."""
    now = now or utc_now()
    due = [d for d in ledger.ungraded() if now >= grading_opens(d)]
    if not due:
        report("Nothing to grade.")
        return 0
    prices = hourly_price(fetch(pd.Timestamp(due[0]), pd.Timestamp(due[-1]), ("FR",))["price_fr"])["price"]
    overdue = False
    for day in due:
        actual = prices.reindex(hourly_index(str(day), str(day))).to_numpy()
        if not np.isfinite(actual).all():
            report(f"Prices for {day} are not complete yet. The next run will try again.")
            overdue |= now.astimezone(PARIS).date() >= day
            continue
        actual = actual.round(4)
        oracle, metrics = score(ledger.day(day), actual)
        ledger.grade(day, actual.tolist(), live.schedule_json(oracle), metrics)
        report(f"Graded {day}: MAE {metrics['mae']:.2f} EUR/MWh, 80% band covered {metrics['hours_covered']}/"
               f"{metrics['n_hours']} hours, PnL CVaR {metrics['pnl_cvar']:.0f}, LP {metrics['pnl_lp']:.0f}, "
               f"fixed schedule {metrics['pnl_tou']:.0f}, oracle {metrics['pnl_oracle']:.0f} EUR")
    return int(overdue)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["lock", "grade", "dry-run"])
    parser.add_argument("--date", type=date.fromisoformat, help="delivery day for dry-run (default: tomorrow)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    if args.job == "dry-run":   # full computation, nothing stored
        day = args.date or utc_now().astimezone(PARIS).date() + pd.Timedelta(days=1).to_pytimedelta()
        print(prepare(day).row()["forecast"])
        return
    if os.environ.get("GITHUB_ACTIONS") and not os.environ.get("DATABASE_URL"):
        sys.exit("DATABASE_URL is not set. Add it under Settings > Secrets and variables > Actions.")
    ledger = Ledger(Database(database_target()))
    ledger.create_schema()
    sys.exit(lock(ledger) if args.job == "lock" else grade(ledger))


if __name__ == "__main__":
    main()
