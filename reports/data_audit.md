# Data audit

Delivery days 2022-01-01 to 2026-12-22 (Europe/Paris), stored on a UTC hourly index: 43,608 rows, 43,608 expected.

## Sources

| Data | Source | Used as |
|---|---|---|
| Day-ahead prices FR, DE-LU, BE, ES | Energy-Charts `/price` | target (FR); lagged features only |
| Load, nuclear, wind, solar, hydro, gas, pumping, CO2 intensity | RTE eCO2mix on ODRE (`eco2mix-national-cons-def`, then `eco2mix-national-tr`) | features lagged to D-2 and D-7; CO2 accounting |
| Day-ahead load, solar, wind forecasts | Energy-Charts `/public_power_forecast`, `forecast_type=day-ahead` | features for delivery day D-1; load forecast of D in the sensitivity run only |
| Generation by source | Energy-Charts `/public_power` | cross-check only |

RTE rows by origin: cons-def: 42,355 h, tr: 1,248 h, no data: 5 h. The real-time feed takes over on 2026-11-01.
RTE and Energy-Charts nuclear output agree: correlation 0.9990, mean gap 135 MW.

## Missing hours

| Series | Missing hours | Missing % | First | Last |
|---|---|---|---|---|
| price_fr | 0 | 0.00 | 2022-01-01 | 2026-12-22 |
| price_de_lu | 0 | 0.00 | 2022-01-01 | 2026-12-22 |
| price_be | 0 | 0.00 | 2022-01-01 | 2026-12-22 |
| price_es | 0 | 0.00 | 2022-01-01 | 2026-12-22 |
| load | 5 | 0.01 | 2022-01-01 | 2026-12-22 |
| nuclear | 5 | 0.01 | 2022-01-01 | 2026-12-22 |
| wind | 5 | 0.01 | 2022-01-01 | 2026-12-22 |
| solar | 5 | 0.01 | 2022-01-01 | 2026-12-22 |
| hydro | 5 | 0.01 | 2022-01-01 | 2026-12-22 |
| gas | 5 | 0.01 | 2022-01-01 | 2026-12-22 |
| pumping | 5 | 0.01 | 2022-01-01 | 2026-12-22 |
| co2 | 5 | 0.01 | 2022-01-01 | 2026-12-22 |
| load_fc_j1 | 5 | 0.01 | 2022-01-01 | 2026-12-22 |
| fc_load | 0 | 0.00 | 2022-01-01 | 2026-12-22 |
| fc_solar | 85 | 0.19 | 2022-01-01 | 2026-12-22 |
| fc_wind_on | 76 | 0.17 | 2022-01-01 | 2026-12-22 |
| fc_wind_off | 13992 | 32.09 | 2023-08-07 | 2026-12-22 |
| ec_nuclear | 35 | 0.08 | 2022-01-01 | 2026-12-22 |
| ec_load | 30 | 0.07 | 2022-01-01 | 2026-12-22 |
| ec_solar | 35 | 0.08 | 2022-01-01 | 2026-12-22 |
| ec_wind_on | 35 | 0.08 | 2022-01-01 | 2026-12-22 |

No FR price hour is missing.

Missing values are never filled in the stored table. Models impute a missing feature with its training-window median (LEAR) or handle it natively (LightGBM). Hours without an actual price are not scored.

## Daylight saving time

| Delivery day | Expected hours | FR price hours | RTE load hours |
|---|---|---|---|
| 2022-03-27 | 23 | 23 | 23 |
| 2022-10-30 | 25 | 25 | 24 |
| 2023-03-26 | 23 | 23 | 23 |
| 2023-10-29 | 25 | 25 | 24 |
| 2024-03-31 | 23 | 23 | 23 |
| 2024-10-27 | 25 | 25 | 24 |
| 2025-03-30 | 23 | 23 | 23 |
| 2025-10-26 | 25 | 25 | 24 |
| 2026-03-29 | 23 | 23 | 23 |
| 2026-10-25 | 25 | 25 | 24 |

RTE gaps: 5 hours, 5 of the affected days being 25-hour days (UTC stamps: 2022-10-30 00:00, 2023-10-29 00:00, 2024-10-27 00:00, 2025-10-26 00:00, 2026-10-25 00:00). On those days RTE publishes a single 02:00 local hour, so the repeated hour has a price but no grid data. The lag matrices use the hour that exists; CO2 accounting interpolates the missing intensity.

Every real delivery hour is forecast, scored and dispatched, so spring days have 23 rows and autumn days 25. Only the 24-column lag matrices need a convention: the skipped 02:00 hour is the mean of 01:00 and 03:00, and the repeated 02:00 hour is averaged.

## Switch to 15-minute prices (SDAC, 1 October 2025)

- FR: first delivery day with 15-minute prices is 2025-10-01.
- DE-LU: first delivery day with 15-minute prices is 2025-10-01.
- BE: first delivery day with 15-minute prices is 2025-10-01.
- ES: first delivery day with 15-minute prices is 2025-10-01.

FR native observations per day: 24 on 2025-09-30, 96 on 2025-10-01.
All 10,753 quarter-hourly FR hours were recomputed independently as the sum of four quarters over 4; largest difference from the table: 1.1e-13 EUR/MWh. Hours with only two or three quarters: 0; such hours would be set to missing, not averaged.

## Negative prices by year (FR, EUR/MWh)

| Year | Hours | Negative hours | Share % | Zero or below | Mean | Std | Min | Max |
|---|---|---|---|---|---|---|---|---|
| 2022 | 8760 | 4 | 0.05 | 8 | 275.9 | 145.8 | -1.4 | 2987.8 |
| 2023 | 8760 | 147 | 1.68 | 184 | 96.9 | 45.5 | -134.9 | 276.1 |
| 2024 | 8784 | 352 | 4.01 | 549 | 58.0 | 40.7 | -87.3 | 284.2 |
| 2025 | 8760 | 513 | 5.86 | 732 | 61.1 | 46.4 | -118.0 | 473.3 |
| 2026 | 8544 | 571 | 6.68 | 677 | 107.9 | 86.4 | -496.9 | 771.3 |

## Genuine forecasts versus realised values

| Variable | Type | Public before D-1 11:00? | Use |
|---|---|---|---|
| Prices, delivery day D-1 and earlier | realised auction result | yes, since D-2 ~13:00 | headline |
| RTE load, nuclear, wind, solar, hydro, gas, pumping, CO2 | realised | yes for D-2 and earlier; D-1 is incomplete | headline, D-2 and D-7 |
| Day-ahead load, wind, solar forecast **for D-1** | genuine forecast | yes, legal deadline D-2 18:00 | headline |
| Day-ahead load forecast **for D** | genuine forecast | legal deadline is two hours before gate closure (D-1 10:00) | sensitivity run only |
| Day-ahead wind and solar forecast **for D** | genuine forecast | **no**: legal deadline is D-1 18:00, after the auction | not used |
| RTE `prevision_j1` **for D** | genuine forecast | RTE does not document the publication hour | not used as a feature |

The deadlines come from Regulation (EU) 543/2013: article 6(2)(b) for load, article 14(2)(d) for wind and solar. Neither portal archives the publication time of each value, so a later revision of the load forecast cannot be excluded. For that reason the headline results use the strictly lagged set, and the run with the day-D load forecast is reported separately in `reports/feature_set_sensitivity.csv`.

Load forecast accuracy (MAPE against realised load): RTE J-1 2.62%, Energy-Charts 2.50%. Median gap between the two: 225 MW.

## Other caveats

- Consolidated RTE data are revised after real time, so lagged features can differ slightly from what was visible on the day.
- `taux_co2` is RTE's estimate of *average* production intensity. CO2 results built on it are not marginal abatement.
- The archive has no day-ahead offshore wind forecast before the first date shown above. It counts as zero until then; French offshore output was small at the time.
- RTE data exclude Corsica. Realised RTE data are half-hourly (consolidated) or 15-minute (real time) and are averaged by hour.
