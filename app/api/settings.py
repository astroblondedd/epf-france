"""Settings read from environment variables. Every one is optional locally."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DIR = ROOT / "app" / "data"


def database_target() -> str | Path:
    """``DATABASE_URL`` when set, otherwise a local SQLite file."""
    url = os.environ.get("DATABASE_URL", "").strip()
    return url or Path(os.environ.get("APP_DATABASE") or ROOT / "data" / "live" / "app.sqlite3")
