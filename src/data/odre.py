"""RTE eCO2mix national data from the ODRE OpenDataSoft portal (no key)."""
from __future__ import annotations

import io

import pandas as pd

from src.config import RAW_DIR
from src.data.http import PacedClient, cached_fetch, year_chunks

BASE = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets"
CONS_DEF = "eco2mix-national-cons-def"
REALTIME = "eco2mix-national-tr"
_CLIENT = PacedClient(min_interval_s=1)

# eCO2mix field -> canonical column
FIELDS = {
    "consommation": "load", "prevision_j1": "load_fc_j1", "nucleaire": "nuclear", "eolien": "wind",
    "solaire": "solar", "hydraulique": "hydro", "gaz": "gas", "pompage": "pumping", "taux_co2": "co2",
}


def parse_csv(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), sep=";", low_memory=False)
    keep = ["date_heure", "nature", *[c for c in FIELDS if c in df.columns]]
    df = df[keep].copy()
    df["date_heure"] = pd.to_datetime(df["date_heure"], utc=True)
    for c in FIELDS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = float("nan")
    df = df.dropna(subset=["date_heure"]).sort_values("date_heure").set_index("date_heure")
    return df.rename(columns=FIELDS)


def _export(dataset: str, where: str, name: str, covers_until: str, refresh: bool) -> pd.DataFrame:
    path = RAW_DIR / "odre" / name
    params = {"where": where, "timezone": "UTC", "delimiter": ";"}
    cached_fetch(_CLIENT, f"{BASE}/{dataset}/exports/csv", params, path, covers_until, refresh)
    return parse_csv(path.read_bytes())


def fetch_eco2mix(start: str, end: str, refresh: bool) -> pd.DataFrame:
    """Native-resolution eCO2mix; consolidated/definitive rows win over real-time ones."""
    frames = []
    for a, b in year_chunks(start, end):
        lo = pd.Timestamp(a) - pd.Timedelta(days=1)
        hi = pd.Timestamp(b) + pd.Timedelta(days=2)
        where = f"date_heure >= date'{lo:%Y-%m-%d}' and date_heure < date'{hi:%Y-%m-%d}'"
        df = _export(CONS_DEF, where, f"cons_def_{a[:4]}.csv", b, refresh)
        df["source"] = "cons-def"
        frames.append(df)
    rt = _export(REALTIME, f"date_heure >= date'{start}'", "tr.csv", end, refresh)
    rt["source"] = "tr"
    cons = pd.concat(frames)
    cons = cons[~cons.index.duplicated(keep="last")]
    # Consolidated rows exist at :15/:45 with null realised values, so decide per hour.
    cons_hours = cons.index[cons["load"].notna()].floor("h").unique()
    rt = rt[~rt.index.duplicated(keep="last")]
    rt = rt[~rt.index.floor("h").isin(cons_hours)]
    cons = cons[cons.index.floor("h").isin(cons_hours)]
    return pd.concat([cons, rt]).sort_index()
