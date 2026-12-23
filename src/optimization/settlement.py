"""Schedules and exact PnL settlement. Needs numpy only, so the web app can import it."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import Battery


@dataclass(frozen=True)
class Schedule:
    charge: np.ndarray     # MWh drawn from the grid, per hour
    discharge: np.ndarray  # MWh delivered to the grid, per hour
    soc: np.ndarray        # MWh, length n + 1


@dataclass(frozen=True)
class Settlement:
    energy_eur: float
    degradation_eur: float
    pnl_eur: float
    throughput_mwh: float
    cycles: float


def simulate_soc(c: np.ndarray, d: np.ndarray, bat: Battery) -> np.ndarray:
    s0 = bat.soc_init_frac * bat.energy_mwh
    return s0 + np.concatenate([[0.0], np.cumsum(bat.eta * c - d / bat.eta)])


def settle(s: Schedule, price: np.ndarray, bat: Battery) -> Settlement:
    """Realised PnL on actual clearing prices, net of losses (via the volumes) and degradation."""
    energy = float(np.dot(price, s.discharge - s.charge))
    throughput = float(s.charge.sum() + s.discharge.sum())
    wear = bat.degradation_eur_per_mwh * throughput
    cycles = float(s.discharge.sum() / bat.eta / bat.energy_mwh)  # equivalent full cycles
    return Settlement(energy, wear, energy - wear, throughput, cycles)
