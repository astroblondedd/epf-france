# Leakage audit

**Result: PASS.** 18,719,006 values compared bit for bit on real data.

## Protocol

For each cut day T the whole production path (features, model fitting, four forecasts, scenarios, dispatch) runs twice: once on the real data, once after corrupting everything that is not public at 11:00 Europe/Paris on T-1:

- all day-ahead prices (FR, DE-LU, BE, ES) for delivery days >= T;
- all realised RTE series for delivery days >= T-1, which is stricter than >= T because day T-1 is still running at 11:00;
- all archived day-ahead forecasts for delivery days >= T.

The corruption is `x -> -3x + N(500, 400)`. Every output for days <= T must be **exactly** unchanged (difference 0, no tolerance). As a positive control, outputs after T must change, which proves the test can see the data (`inf` means a missing value was filled by the corruption). The time-of-use schedule is fixed, so it has no positive control.

The test suite also plants a deliberate leak (same-day price as a feature) and checks it is caught.

## Headline feature set (`strict`)

| Cut T | Artefact | Values checked (days <= T) | Max change, days <= T | Max change, days > T |
|---|---|---:|---:|---:|
| 2024-03-31 | features | 1,930,894 | 0 | 1513 |
| 2024-03-31 | forecast: naive | 5,995 | 0 | 1267 |
| 2024-03-31 | forecast: lear | 5,995 | 0 | 940.9 |
| 2024-03-31 | forecast: lgbm | 5,995 | 0 | 159.3 |
| 2024-03-31 | forecast: lgbm_cqr | 5,995 | 0 | 164.5 |
| 2024-03-31 | schedule: naive_tou | 501 | 0 | 1.776e-15 |
| 2024-03-31 | schedule: deterministic_lp | 501 | 0 | 16 |
| 2024-03-31 | schedule: stochastic_cvar | 501 | 0 | 10.66 |
| 2024-10-27 | features | 2,424,912 | 0 | inf |
| 2024-10-27 | forecast: naive | 6,005 | 0 | 894.7 |
| 2024-10-27 | forecast: lear | 6,005 | 0 | 1005 |
| 2024-10-27 | forecast: lgbm | 6,005 | 0 | 148.3 |
| 2024-10-27 | forecast: lgbm_cqr | 6,005 | 0 | 160 |
| 2024-10-27 | schedule: naive_tou | 507 | 0 | 4.441e-15 |
| 2024-10-27 | schedule: deterministic_lp | 507 | 0 | 16 |
| 2024-10-27 | schedule: stochastic_cvar | 507 | 0 | 16 |
| 2025-05-11 | features | 2,885,806 | 0 | 1565 |
| 2025-05-11 | forecast: naive | 5,995 | 0 | 1237 |
| 2025-05-11 | forecast: lear | 5,995 | 0 | 1084 |
| 2025-05-11 | forecast: lgbm | 5,995 | 0 | 171.2 |
| 2025-05-11 | forecast: lgbm_cqr | 5,995 | 0 | 176.3 |
| 2025-05-11 | schedule: naive_tou | 504 | 0 | 2.665e-15 |
| 2025-05-11 | schedule: deterministic_lp | 504 | 0 | 16 |
| 2025-05-11 | schedule: stochastic_cvar | 504 | 0 | 16 |
| 2025-10-01 | features | 3,222,142 | 0 | 1545 |
| 2025-10-01 | forecast: naive | 6,000 | 0 | 1148 |
| 2025-10-01 | forecast: lear | 6,000 | 0 | 670.6 |
| 2025-10-01 | forecast: lgbm | 6,000 | 0 | 122.7 |
| 2025-10-01 | forecast: lgbm_cqr | 6,000 | 0 | 134.4 |
| 2025-10-01 | schedule: naive_tou | 504 | 0 | 2.665e-15 |
| 2025-10-01 | schedule: deterministic_lp | 504 | 0 | 16 |
| 2025-10-01 | schedule: stochastic_cvar | 504 | 0 | 16 |
| 2026-08-15 | features | 3,970,078 | 0 | 1387 |
| 2026-08-15 | forecast: naive | 6,000 | 0 | 1230 |
| 2026-08-15 | forecast: lear | 6,000 | 0 | 856.5 |
| 2026-08-15 | forecast: lgbm | 6,000 | 0 | 160.5 |
| 2026-08-15 | forecast: lgbm_cqr | 6,000 | 0 | 176.7 |
| 2026-08-15 | schedule: naive_tou | 504 | 0 | 3.553e-15 |
| 2026-08-15 | schedule: deterministic_lp | 504 | 0 | 16 |
| 2026-08-15 | schedule: stochastic_cvar | 504 | 0 | 16 |

## Sensitivity feature set (`j1load`)

The load forecast for day T itself is an allowed input here, so load forecasts are corrupted from T+1. This test cannot prove when that forecast was published; see `data_audit.md`.

| Cut T | Artefact | Values checked (days <= T) | Max change, days <= T | Max change, days > T |
|---|---|---:|---:|---:|
| 2026-08-15 | features | 4,132,122 | 0 | 1387 |
| 2026-08-15 | forecast: naive | 6,000 | 0 | 1230 |
| 2026-08-15 | forecast: lear | 6,000 | 0 | 9679 |
| 2026-08-15 | forecast: lgbm | 6,000 | 0 | 215.9 |
| 2026-08-15 | forecast: lgbm_cqr | 6,000 | 0 | 232.3 |
| 2026-08-15 | schedule: naive_tou | 504 | 0 | 3.553e-15 |
| 2026-08-15 | schedule: deterministic_lp | 504 | 0 | 16 |
| 2026-08-15 | schedule: stochastic_cvar | 504 | 0 | 16 |

## Declared availability of every feature family

| Prefix | Source | Latest delivery day used | Public since |
|---|---|---|---|
| `p_` | FR day-ahead price | D-1 | D-2 ~13:00 |
| `vol_` | FR day-ahead price | D-1 | D-2 ~13:00 |
| `lvl_` | FR day-ahead price | D-1 | D-2 ~13:00 |
| `sp_` | DE-LU/BE/ES day-ahead price | D-1 | D-2 ~13:00 |
| `g_` | RTE eCO2mix realised | D-2 | D-1 00:00 (real-time feed) |
| `f1_` | archived day-ahead forecast | D-1 | D-2 18:00 at the latest |
| `f0_` | day-ahead load forecast for D | D | D-1 10:00 (Reg. 543/2013 art. 6; vintage not archived) |
| `cal_` | calendar | D | always known |

## What this audit does not cover

- **Data vintages.** RTE consolidated series are revised after the fact. The lags are safe in time, but the values may differ slightly from what the real-time feed showed on the day.
- **Long memory.** Each audit run starts its walk-forward 49 days before T to stay fast. The code path is the production one, but calibration windows are shorter than in the full backtest.
- **Hyperparameters.** They were chosen on 2023 only (`reports/burnin_tuning.csv`); that is a matter of protocol, not something a perturbation can test.
