# French day-ahead electricity: probabilistic forecasts and battery dispatch

Phase 1: data pipeline, causal forecasts, stochastic storage optimiser and audits. No API key needed.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m src.cli              # full run; reuses data/raw when present
python -m src.cli --current    # also re-fetch recent data that may have been revised
python -m src.cli --end 2026-12-22   # pin the last delivery day
python -m src.tune             # burn-in tuning on 2023 only
python -m pytest
```

The first run downloads about 50 files. Energy-Charts allows two requests a minute, so allow 10 to 15 minutes for it.

| Path | Content |
|---|---|
| `src/data` | fetching, caching, DST and 15-minute handling, data audit |
| `src/features` | causal panel, with a declared publication time for every feature family |
| `src/models` | naive, LEAR, LightGBM quantiles, adaptive conformal calibration, scenarios |
| `src/optimization` | battery LP, CVaR program, backtest |
| `src/eval` | metrics, leakage audit, figures |
| `reports` | all results |
| `docs/math_notes.md` | derivations |
