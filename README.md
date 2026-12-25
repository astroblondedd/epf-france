# French day-ahead power: probabilistic forecasts and battery dispatch

Forecasts the 24 hourly prices of the French day-ahead auction, turns them into a battery schedule, and locks both in a
database before the auction closes at 12:00 Paris time. Once prices are out, each locked day is graded. The site runs
for free on Vercel, Neon and GitHub Actions. No data source needs an API key.

![Replay of 1 May 2026](docs/screenshots/replay.png)

| Tab | What it shows |
|---|---|
| Day-Ahead Desk | latest locked day: price bands, battery schedule, negative-price alert, PNG export |
| Replay & Stress Days | any day since 2024, with sliders that re-solve the battery schedule |
| Track Record | live graded days; the labelled backtest until the first one exists |
| Methodology & Audit | models, CVaR, calendar rules, causality audit |

## Results

Out of sample, 1 January 2024 to 22 December 2026: 1,087 days, 26,088 hours. Hyperparameters were fixed on 2023.

| Forecast | MAE | RMSE | Pinball | 80% coverage | Winkler | Negative-price F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Conformal LightGBM** (live model) | 19.20 | 28.16 | **6.93** | **80.0%** | **93.1** | 0.568 |
| LEAR | **19.10** | **28.00** | 6.94 | 76.8% | 94.2 | 0.566 |
| LightGBM, uncalibrated | 19.20 | 28.17 | 6.98 | 67.6% | 95.3 | **0.569** |
| Seasonal naive | 27.09 | 40.64 | 10.32 | 76.7% | 147.4 | 0.491 |

Prices are in EUR/MWh. LEAR and conformal LightGBM are level on pinball loss (95% interval of the difference: −0.14 to
+0.11). LightGBM runs live because its 80% band is calibrated.

| Dispatch, 10 MW / 20 MWh | Profit | EUR/MW a year | Of perfect foresight | Worst 5% of days | Cycles a day |
|---|---:|---:|---:|---:|---:|
| **CVaR** (λ = 0.10) | €1,141,269 | 38,349 | 81.5% | −€12 | 1.33 |
| LP on the median | €1,137,005 | 38,205 | 81.2% | −€31 | 1.26 |
| Fixed time-of-use schedule | €900,824 | 30,269 | 64.4% | −€331 | 1.67 |
| Perfect foresight | €1,399,873 | 47,038 | 100% | €147 | 1.40 |

Profits use auction prices, after losses and €5/MWh of wear. CVaR and LP earn the same within noise (95% interval of the
difference: −€4.7 to +€12.4 a day). CVaR's gain is milder bad days.

![Forecast fan chart](reports/figures/fan_chart.png)
![Calibration and pinball loss by hour](reports/figures/calibration.png)
![Cumulative profit](reports/figures/cumulative_pnl.png)

## The ledger

`daily_forecasts_ledger` holds one row per delivery day D. Database triggers enforce the rules, on Postgres and SQLite:

- A forecast is refused at or after 12:00 Paris time on D−1. The database's own clock decides.
- Stored forecasts and grades cannot be updated, replaced or deleted.
- A grade is refused before 13:30 Paris time on D−1.
- Days without a lock are listed as missed.

The owner of a database can always remove its triggers. That is why the lock job also prints each row's SHA-256
fingerprint in the GitHub Actions log, which gives a second, dated record outside the database.

## Run it locally

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app.api.main:app      # API on port 8000
cd app\web; npm install; npm run dev                  # site on http://127.0.0.1:5173
```

Without `DATABASE_URL` the app uses SQLite in `data/live/`.

| Command | What it does |
|---|---|
| `python -m app.jobs lock` | download, forecast, solve and lock tomorrow (about 2 minutes) |
| `python -m app.jobs grade` | grade every locked day whose prices are out |
| `python -m app.jobs dry-run` | compute tomorrow without storing anything |
| `python -m src.cli --current` | rebuild the whole backtest (Phase 1) |
| `python -m app.build_bundle` | refresh `app/data/` after a new backtest |
| `python -m pytest` | all tests; set `TEST_DATABASE_URL` to test the ledger on Postgres too |

## Deploy for $0

1. **Neon.** Create a free project and copy its pooled connection string.
2. **GitHub.** In Settings > Secrets and variables > Actions, save it as `DATABASE_URL`. Then run the
   *Daily auction jobs* workflow once with `grade`. It creates the tables and reports "Nothing to grade".
3. **Vercel.** Build the package and drop the `build/vercel` folder itself (the one that holds
   `main.py`, not a folder around it) on vercel.com/new:

   ```powershell
   .venv\Scripts\python -m deploy.build_vercel
   ```

4. **Connect them.** In the Vercel project, open Settings > Environment Variables, add `DATABASE_URL` and redeploy.
   `/health` should then answer `"backend": "postgresql"` and `"ledger_ready": true`.

The lock is tried at 01:30, 04:30, 07:30, 10:30 and 11:15, and the grade at 14:30 and 18:00, Paris time in winter and
summer. GitHub can start a scheduled run hours late, which is why the lock starts at night. The model only
uses hours up to midnight, so a night run sees the same days of data, and the first complete forecast stands. If no run
succeeds before 12:00, the day is marked as missed. When Energy-Charts is down, prices come from SMARD.de and the load
forecast from RTE; the Spanish price and the wind and solar forecasts are then left out and listed in the ledger row.

- To publish a new version of the site, build again and drop the folder on the Vercel project. Pushing to GitHub updates
  the jobs, not the site.
- GitHub pauses schedules in public repositories after 60 days without activity. Any commit or a click on *Enable*
  restarts them.
- In a private repository the jobs use part of the free Actions minutes, an estimated 10 minutes a day.
- Each lock refits the weeks since the last backtest. Every few months, run the two rebuild commands above and commit
  `app/data/` to keep it quick.

## Layout

| Path | Content |
|---|---|
| `src/` | Phase 1: data, features, models, optimisation, evaluation |
| `app/api/` | API, ledger, what-if solver (needs only numpy, HiGHS and SQLAlchemy) |
| `app/live.py`, `app/jobs.py` | live forecast, daily lock and grade |
| `app/data/` | frozen backtest and starting point of the live forecast |
| `app/web/` | the site (React, Tailwind, Recharts) |
| `deploy/` | Vercel package |
| `reports/`, `docs/math_notes.md` | results, audits, derivations |

Data: [Energy-Charts](https://energy-charts.info) (Fraunhofer ISE), Bundesnetzagentur | [SMARD.de](https://www.smard.de)
(CC BY 4.0, prices when Energy-Charts is down) and
[RTE éCO2mix](https://odre.opendatasoft.com) on ODRÉ. Not trading advice.
