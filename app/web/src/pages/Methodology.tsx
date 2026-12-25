import type { ReactNode } from "react";
import { useJson } from "../api";
import { Notice, Panel } from "../components/Panel";
import { euro, number, percent } from "../format";
import type { MethodologyData } from "../types";

const MODELS: Record<string, string> = {
  lgbm_cqr: "Conformal LightGBM",
  lear: "LEAR",
  lgbm: "LightGBM, uncalibrated",
  naive: "Seasonal naive",
};
const STRATEGIES: Record<string, string> = {
  stochastic_cvar: "CVaR",
  deterministic_lp: "LP",
  naive_tou: "Fixed schedule",
  oracle: "Perfect foresight",
};
const TIMELINE: [string, string][] = [
  ["D−2, 13:00", "Prices for D−1 are published. They are the newest prices the model uses."],
  ["D−1, 00:00", "RTE's measurements for D−2 are complete: demand, nuclear, wind, solar, CO₂."],
  ["D−1, 01:30 to 11:15", "The forecast and the schedules are computed and locked. Up to five runs try; the first complete one stands."],
  ["D−1, 12:00", "The auction closes. From here the database refuses any forecast for day D."],
  ["D−1, 13:30", "Prices for day D are out. The locked forecast is graded once, at 14:30 or 18:00."],
];

export default function Methodology() {
  const { data, failed } = useJson<MethodologyData>("/api/methodology");
  if (failed) return <Notice>This page could not be loaded. Reload it to try again.</Notice>;
  if (!data) return <Notice>Loading the methodology.</Notice>;
  const { tables, negative_prices: negative, leakage } = data;
  const model = (name: string) => tables.forecast_comparison.find((row) => row.model === name)!;
  const plan = (name: string) => tables.dispatch_comparison.find((row) => row.strategy === name)!;
  const tie = tables.forecast_significance.find((row) => String(row.comparison) === "lgbm_cqr minus lear")!;
  const gap = tables.dispatch_significance.find((row) => String(row.comparison) === "stochastic_cvar minus deterministic_lp")!;
  const [cvar, lp] = [plan("stochastic_cvar"), plan("deterministic_lp")];

  return (
    <div className="space-y-4">
      <Panel title="What is known, and when">
        <ol className="grid gap-5 sm:grid-cols-2 lg:grid-cols-5">
          {TIMELINE.map(([when, what]) => (
            <li key={when} className="border-t-2 border-line pt-3">
              <p className="font-figure text-xl font-semibold leading-none">{when}</p>
              <p className="mt-2 text-sm leading-relaxed text-soft">{what}</p>
            </li>
          ))}
        </ol>
        <p className="mt-5 text-xs text-soft">D is the delivery day. All times are Paris time.</p>
      </Panel>

      <div className="grid gap-4 lg:grid-cols-2">
        <Panel title="Two forecasters, nearly tied">
          <Text>
            <p>
              <b>LEAR</b> is a linear model per hour. A lasso penalty keeps only the useful inputs, and prices pass through
              an asinh transform, which tames spikes and accepts negative values.
            </p>
            <p>
              <b>Conformal LightGBM</b> predicts five quantiles with boosted trees, then widens or narrows them using its own
              misses over the last 90 days. The correction adapts when volatility changes.
            </p>
            <p>
              On pinball loss the two are statistically level: the 95% interval for the difference runs from{" "}
              {number(tie.ci95_low, 2)} to {number(tie.ci95_high, 2)}. LightGBM runs live because its 80% band holds{" "}
              {percent(model("lgbm_cqr").coverage_80, 1)} of prices, against {percent(model("lear").coverage_80, 1)} for LEAR.
            </p>
          </Text>
          <Table
            head={["Model", "MAE", "Pinball", "80% band", "Winkler"]}
            rows={Object.keys(MODELS).map((name) => {
              const row = model(name);
              return [MODELS[name], number(row.mae, 2), number(row.mean_pinball, 2), percent(row.coverage_80, 1), number(row.winkler_80, 1)];
            })}
          />
        </Panel>

        <Panel title="What the CVaR term does">
          <Text>
            <p>
              Profit is linear in prices, so a schedule's expected profit depends only on average prices. Adding scenarios
              cannot raise it. What they add is the spread: which hours tend to go wrong together.
            </p>
            <p>
              The CVaR program subtracts λ times the average loss in the worst 5% of scenarios. Among schedules of similar
              expected profit, it picks the one with the milder bad days.
            </p>
            <p>
              In the backtest the worst 5% of days averaged {euro(cvar.cvar5pct_day_pnl_eur)} with CVaR and{" "}
              {euro(lp.cvar5pct_day_pnl_eur)} with the LP. Total profit was the same within noise: the difference is{" "}
              {euro(gap.mean_eur_per_day, 1)} a day, with a 95% interval from {euro(gap.ci95_low, 1)} to {euro(gap.ci95_high, 1)}.
              It does not win every time. On 1 May 2026 it earned less than the LP.
            </p>
          </Text>
          <Table
            head={["Strategy", "€/MW a year", "Of perfect", "Worst 5% days", "Loss days"]}
            rows={Object.keys(STRATEGIES).map((name) => {
              const row = plan(name);
              return [
                STRATEGIES[name],
                number(row.annualized_eur_per_mw_yr),
                percent(row.pct_of_oracle / 100, 1),
                euro(row.cvar5pct_day_pnl_eur),
                percent(row.loss_days_pct / 100, 1),
              ];
            })}
          />
        </Panel>

        <Panel title="Causality audit">
          <div className="mb-4 flex items-baseline gap-3">
            <p className="font-figure text-5xl font-semibold leading-none">{leakage.result === "PASS" ? "Passed" : "Failed"}</p>
            <p className="text-sm text-soft">{number(leakage.values_checked)} values compared bit for bit</p>
          </div>
          <Text>
            <p>
              For five cut days, every price and grid value that was not yet public was replaced by noise, and the whole
              pipeline ran again. No feature, forecast or schedule up to the cut day changed by a single bit. Values after it
              did change, which shows the test can see the data.
            </p>
            <p>
              The live job blanks the same values before it forecasts. Run on a past day, it returns the backtest forecast
              exactly.
            </p>
            <p>
              One limit remains. RTE revises its measurements afterwards, so backtest inputs can differ slightly from what was
              visible on the day. The live record does not have this problem.
            </p>
          </Text>
        </Panel>

        <Panel title="Market calendar rules">
          <Text>
            <p>
              <b>15-minute prices.</b> Since delivery day 1 October 2025 the auction clears every quarter of an hour. Each
              hourly price here is the exact mean of its four quarters. An hour with a missing quarter counts as missing.
            </p>
            <p>
              <b>Clock changes.</b> Days have 23 hours in March and 25 in October. Every real hour is forecast, dispatched and
              graded. Data is stored in UTC and mapped to Paris days.
            </p>
            <p>
              <b>Day-ahead wind and solar forecasts for D are not used.</b> Their legal deadline is 18:00 on D−1, after the
              auction. The load forecast for D is due by 10:00, but no archive proves when each value appeared, so it is kept
              out of the headline model too.
            </p>
          </Text>
        </Panel>
      </div>

      <Panel title="Negative prices are becoming common">
        <Table
          head={["Year", "Negative hours", "Share of hours", "Average price", "Lowest", "Highest"]}
          rows={negative.map((row) => [
            String(row.year),
            number(row.negative),
            percent(row.negative / row.hours, 2),
            number(row.mean, 1),
            number(row.min, 1),
            number(row.max, 1),
          ])}
        />
        <p className="mt-3 text-xs text-soft">French day-ahead prices in EUR/MWh. 2026 runs to 22 December.</p>
      </Panel>

      <p className="px-1 text-xs leading-relaxed text-soft">
        Data: Fraunhofer ISE Energy-Charts (prices, forecasts), Bundesnetzagentur | SMARD.de (backup prices, CC BY 4.0) and RTE éCO2mix on ODRÉ (grid). Forecast and profit tables cover{" "}
        {number(plan("oracle").days)} days from 1 January 2024. The battery is a price taker with 88% round-trip efficiency and a
        wear cost of €5 per MWh. Not trading advice. Model {data.model_version}.
      </p>
    </div>
  );
}

function Text({ children }: { children: ReactNode }) {
  return <div className="space-y-3 text-sm leading-relaxed text-soft [&_b]:font-semibold [&_b]:text-ink">{children}</div>;
}

function Table({ head, rows }: { head: string[]; rows: string[][] }) {
  return (
    <div className="mt-5 overflow-x-auto first:mt-0">
      <table className="w-full min-w-104 text-sm tabular-nums">
        <thead className="text-xs text-soft">
          <tr>
            {head.map((name, index) => (
              <th key={name} className={`pb-2 font-normal ${index ? "pl-3 text-right" : "text-left"}`}>
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, position) => (
            <tr key={row[0]} className={`border-t border-line ${position === 0 && head[0] !== "Year" ? "font-semibold" : ""}`}>
              {row.map((cell, index) => (
                <td key={index} className={`py-2 ${index ? "pl-3 text-right" : ""}`}>
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
