"""The web API: ``uvicorn app.api.main:app``."""
from __future__ import annotations

import logging
import time
from datetime import date
from functools import lru_cache
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.api import track_record, whatif
from app.api.clock import PARIS, gate_closure, next_delivery_day, utc_now
from app.api.database import Database
from app.api.ledger import Ledger
from app.api.replay import DEFAULT_BATTERY, PRESETS, backtest, day_view
from app.api.settings import database_target

log = logging.getLogger(__name__)
app = FastAPI(title="French day-ahead dispatch desk", version="2.0.0", docs_url="/api/docs", redoc_url=None,
              openapi_url="/api/openapi.json")


@lru_cache(maxsize=1)
def ledger() -> Ledger:
    """The API only reads. Tables and triggers are created by ``app.jobs``."""
    return Ledger(Database(database_target()))


@app.exception_handler(SQLAlchemyError)
def database_down(_: Request, error: SQLAlchemyError) -> JSONResponse:
    log.error("database error: %s", type(error).__name__)
    return JSONResponse({"detail": "The ledger database is not reachable. Try again in a minute."}, 503)


def cache(response: Response, seconds: int) -> None:
    """Let Vercel's CDN answer repeats, which also lets a free Neon database sleep."""
    response.headers["Cache-Control"] = f"public, max-age=0, s-maxage={seconds}, stale-while-revalidate={seconds}"


def auction_clock() -> dict[str, str]:
    now = utc_now()
    day = next_delivery_day(now)
    return {"now": now.isoformat(timespec="seconds"), "next_delivery_date": day.isoformat(),
            "gate_closure": gate_closure(day).isoformat()}


def find_day(delivery_date: str) -> tuple[dict[str, Any], bool]:
    """A backtest day, else a locked live day. The flag says whether it is live."""
    try:
        day = date.fromisoformat(delivery_date)
    except ValueError:
        raise HTTPException(422, "Use a date like 2026-05-01.") from None
    if row := backtest().day(day.isoformat()):
        return row, False
    if ledger().exists() and (row := ledger().day(day)):
        return row, True
    raise HTTPException(404, f"No forecast for {day}. The backtest runs from {backtest().first} to {backtest().last}.")


@app.get("/health")
@app.get("/api/health", include_in_schema=False)
def health(response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    started = time.perf_counter()
    db: dict[str, Any] = {"connected": False}
    try:
        book = ledger()
        db["backend"] = book.database.dialect
        ready = book.exists()
        db |= {"connected": True, "ledger_ready": ready, **(book.counts() if ready else {}),
               "latency_ms": round(1000 * (time.perf_counter() - started), 1)}
    except Exception as error:   # driver messages can contain the host name, so only the type is logged
        log.error("health check failed: %s", type(error).__name__)
        response.status_code = 503
    return {"status": "ok" if db["connected"] else "degraded", "database": db,
            "backtest": {"first_day": backtest().first, "last_day": backtest().last, "days": len(backtest().days)},
            "model_version": backtest().info["model_version"], "auction": auction_clock(),
            "paris_time": utc_now().astimezone(PARIS).isoformat(timespec="seconds")}


@app.get("/api/auction")
def auction(response: Response) -> dict[str, str]:
    """Clock for the page header. Does not touch the database."""
    response.headers["Cache-Control"] = "no-store"
    return auction_clock()


@app.get("/api/desk")
def desk(response: Response) -> dict[str, Any]:
    """The latest locked day. Before the first lock: the last backtest day, labelled as such."""
    cache(response, 60)
    row = ledger().day() if ledger().exists() else None
    day = day_view(row, live=True) if row else day_view(backtest().day(backtest().last), live=False)
    return {"day": day}


@app.get("/api/calendar")
def calendar(response: Response) -> dict[str, Any]:
    cache(response, 3600)
    return {"first": backtest().first, "last": backtest().last, "presets": PRESETS, "battery": DEFAULT_BATTERY}


@app.get("/api/days/{delivery_date}")
def one_day(delivery_date: str, response: Response) -> dict[str, Any]:
    row, live = find_day(delivery_date)
    cache(response, 60 if live else 86400)
    return day_view(row, live)


@app.post("/api/dispatch/what-if")
def what_if(request: whatif.WhatIf) -> dict[str, Any]:
    return whatif.solve(find_day(request.delivery_date)[0], request)


@app.get("/api/track-record")
def record(response: Response, view: Literal["auto", "backtest"] = "auto") -> dict[str, Any]:
    cache(response, 60)
    locked = ledger().summary() if ledger().exists() else []
    return track_record.build(locked, utc_now(), view)


@app.get("/api/methodology")
def methodology(response: Response) -> dict[str, Any]:
    cache(response, 86400)
    info = backtest().info
    return {k: info[k] for k in ("tables", "negative_prices", "leakage", "model_version")}
