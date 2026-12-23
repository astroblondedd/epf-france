"""Central configuration.

Every hyperparameter is fixed here, before the scored window (2024 onwards) is touched.
Values marked "burn-in" were chosen by ``python -m src.tune`` on 2023-07-01..2023-12-31 only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TZ = "Europe/Paris"
QUANTILES: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
QCOLS: tuple[str, ...] = ("q10", "q25", "q50", "q75", "q90")
ZONES: dict[str, str] = {"FR": "price_fr", "DE-LU": "price_de_lu", "BE": "price_be", "ES": "price_es"}


@dataclass(frozen=True)
class Battery:
    power_mw: float = 10.0
    energy_mwh: float = 20.0
    round_trip_eff: float = 0.88
    soc_min_frac: float = 0.10
    soc_max_frac: float = 0.90
    soc_init_frac: float = 0.50
    degradation_eur_per_mwh: float = 5.0  # per MWh of AC throughput (charge + discharge)

    @property
    def eta(self) -> float:
        """One-way efficiency: losses split evenly between charge and discharge."""
        return self.round_trip_eff**0.5


@dataclass(frozen=True)
class Config:
    # --- sample windows (delivery days, Europe/Paris) ---
    data_start: str = "2022-01-01"
    walk_start: str = "2023-01-01"   # first out-of-sample forecast; feeds residual/conformal windows
    burnin_eval_start: str = "2023-07-01"
    burnin_eval_end: str = "2023-12-31"
    test_start: str = "2024-01-01"

    # --- walk-forward ---
    refit_every_days: int = 7
    feature_set: str = "strict"      # "strict" | "j1load"

    # --- causal location/scale used by the asinh transform ---
    scale_window_days: int = 28
    scale_floor: float = 5.0         # EUR/MWh

    # --- LEAR (burn-in) ---
    lear_window_days: int = 730
    lear_max_iter: int = 2000

    # --- residual quantiles for the naive and LEAR models ---
    residual_window_days: int = 90

    # --- LightGBM quantile regression (burn-in) ---
    lgbm_window_days: int = 730
    lgbm_params: dict = field(default_factory=lambda: {
        "n_estimators": 300,
        "learning_rate": 0.04,
        "num_leaves": 15,
        "min_child_samples": 100,
        "colsample_bytree": 0.5,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_lambda": 1.0,
        "max_bin": 63,             # coarser histograms: about twice as fast
    })

    # --- adaptive conformal calibration (burn-in) ---
    conformal_window_days: int = 90
    conformal_min_days: int = 28
    aci_gamma: float = 0.005

    # --- scenarios ---
    n_scenarios: int = 50
    copula_window_days: int = 180
    copula_shrinkage: float = 0.05
    tail_default: float = 0.35       # exponential-tail scale / (q90 - q10) before history exists

    # --- risk-aware dispatch (burn-in) ---
    cvar_alpha: float = 0.95
    # 0.10 costs 0.3% of burn-in PnL and halves the mean loss of the worst 5% of days.
    risk_lambda: float = 0.10

    seed: int = 20240101
    n_jobs: int = -1
    battery: Battery = field(default_factory=Battery)


CFG = Config()
