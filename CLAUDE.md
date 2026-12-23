# Project: French Day-Ahead Electricity Probabilistic Forecasting & Stochastic Storage Dispatch

## Objective
Build a reproducible, zero-leakage quantitative energy pipeline for the French wholesale electricity market (EPEX SPOT FR):
1. Forecast all 24 hourly day-ahead prices for delivery day D (point + calibrated probabilistic quantiles q10..q90) using only information available before EPEX gate closure (12:00 CET/CEST on day D-1).
2. Feed those forecasts into a convex battery storage & flexible-load dispatch optimizer (comparing naive rules, deterministic LP, risk-aware CVaR stochastic LP, and a perfect-foresight oracle) to measure realized out-of-sample PnL, risk, and CO2 impact.

## Non-Negotiable Engineering & Quantitative Rules
1. **Strict Gate-Closure Causality (Zero Lookahead):**
   - For delivery day D (00:00–23:00 Europe/Paris), every feature must be publicly available strictly before **11:00 Europe/Paris on day D-1** (1 hour before the 12:00 gate closure).
   - Realized prices, load, nuclear output, and CO2 intensity are ONLY allowed as lags available by D-1 11:00 (e.g., D-1 prices are known since D-2 13:00; D-2 and D-7 realized load/generation are safe; NEVER use realized day-D load, wind, solar, or neighbor prices as features).
   - Day-D exogenous features are ONLY allowed if they are genuine day-ahead *forecasts* (e.g., RTE J-1 load forecast, Energy-Charts day-ahead wind/solar/load forecasts, or weather forecasts). If a source mixes realized and forecast values or lacks historical archived forecasts, document that explicitly in `reports/data_audit.md` and keep a strictly causal price-and-lag-only feature set benchmarked cleanly.
   - Include a perturbation-based causality test: perturb all prices and grid series from delivery day T onward and assert zero change in any feature, forecast, or dispatch schedule for days <= T.
2. **Real-World European Power Market Hygiene:**
   - Normalize all time indices internally to UTC and map explicitly to `Europe/Paris` delivery days.
   - Handle **Daylight Saving Time** cleanly (23-hour spring-forward and 25-hour fall-back days—never crash or silently drop hours).
   - Handle the **1 October 2025 SDAC 15-minute MTU transition** explicitly: starting delivery day 2025-10-01, EPEX SPOT day-ahead prices switched from 60-min to 15-min clearing intervals; aggregate 15-min clearing prices to the official 60-min hourly index via exact arithmetic mean of each hour's four quarter-hours and log the resolution transition in `reports/data_audit.md`.
3. **Honest Benchmarking & No Metric Gaming:**
   - Never tune hyperparameters on the scored test window. Fix hyperparameters on the burn-in window in `src/config.py`.
   - Score strictly out-of-sample using **Pinball Loss / CRPS**, **MAE**, **RMSE**, **80% interval empirical coverage (Winkler score)**, and **tail metrics** (negative-price hour F1/Brier score and top-5% spike capture).
   - In the dispatch backtest, always evaluate realized PnL on *actual* clearing prices (never forecasted prices), include round-trip efficiency losses and battery cycling/degradation cost, and report honest gaps vs. the perfect-foresight oracle.
4. **Clarity & Interview Ownership:**
   - Keep code modular, typed, and well-tested (`pytest`, clean `src/data`, `src/features`, `src/models`, `src/optimization`, `src/eval`).
   - Do not leave unfinished TODO stubs; implement everything cleanly, and write `docs/math_notes.md` deriving every model and LP constraint in clear undergraduate applied-math notation (MP* level).