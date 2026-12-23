import { TriangleAlert } from "lucide-react";
import { useState } from "react";
import { useJson } from "../api";
import { DispatchChart } from "../components/DispatchChart";
import { ExportButton } from "../components/ExportButton";
import { FanChart } from "../components/FanChart";
import { HourlyTable } from "../components/HourlyTable";
import { Figure, Notice, Panel, Switcher } from "../components/Panel";
import { PlanTable } from "../components/PlanTable";
import { dayName, euro, number, parisTime, percent } from "../format";
import type { Day, Hour } from "../types";

export const ALERT_LEVEL = 0.2;

export function Desk() {
  const { data, failed } = useJson<{ day: Day }>("/api/desk", 300_000);
  const [choice, setChoice] = useState<"cvar" | "lp">("cvar");
  if (failed && !data) return <Notice>The desk could not be loaded. Reload the page to try again.</Notice>;
  if (!data) return <Notice>Loading the latest forecast.</Notice>;
  const { day } = data;
  const plan = day.plans[choice];
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-figure text-4xl font-semibold leading-none sm:text-5xl">{dayName(day.delivery_date)}</h1>
          <Status day={day} />
        </div>
        <ExportButton day={day} choice={choice} />
      </div>
      <Headline day={day} choice={choice} />
      <NegativeAlert hours={day.hours} />
      <FanChart hours={day.hours} />
      <div className="grid gap-4 lg:grid-cols-[5fr_3fr]">
        <Panel
          title={`Battery schedule, ${number(day.battery.power_mw)} MW / ${number(day.battery.energy_mwh)} MWh`}
          aside={<Switcher label="Strategy" value={choice} options={[["cvar", "CVaR"], ["lp", "LP"]]} onChange={setChoice} />}
        >
          <DispatchChart hours={day.hours} plan={plan} powerMw={day.battery.power_mw} />
        </Panel>
        <Panel title="Profit by strategy">
          <PlanTable plans={day.plans} />
        </Panel>
      </div>
      <HourlyTable hours={day.hours} plan={plan} />
    </div>
  );
}

function Status({ day }: { day: Day }) {
  if (day.status === "backtest") {
    return (
      <p className="mt-2 max-w-3xl text-sm leading-relaxed text-soft">
        <span className="font-semibold text-warn">Backtest preview, not locked live.</span> No forecast has been locked yet,
        so this is the last day of the backtest. It used only data available before that day's auction.
      </p>
    );
  }
  return (
    <p className="mt-2 text-sm leading-relaxed text-soft">
      <span className="font-semibold text-ink">
        Locked on {parisTime(day.locked_at!, true)} Paris time, before the 12:00 gate closure.
      </span>{" "}
      {day.status === "graded" ? "Graded on the published prices." : "Prices are published after 13:30."}{" "}
      <span title={`SHA-256 ${day.sha256}`}>
        Fingerprint {day.sha256!.slice(0, 10)}
        {day.hash_ok === false && ", which does not match the stored forecast"}.
      </span>
    </p>
  );
}

function Headline({ day, choice }: { day: Day; choice: "cvar" | "lp" }) {
  const { hours, metrics } = day;
  const plan = day.plans[choice];
  const by = (pick: "max" | "min") =>
    hours.reduce((best, hour) => ((pick === "max" ? hour.q50 > best.q50 : hour.q50 < best.q50) ? hour : best));
  const mean = hours.reduce((sum, hour) => sum + hour.q50, 0) / hours.length;
  const [high, low] = [by("max"), by("min")];
  return (
    <section aria-label="Key figures" className="grid grid-cols-2 gap-x-6 gap-y-5 rounded-xl bg-card p-5 sm:grid-cols-3 lg:grid-cols-6">
      <Figure label="Average price (P50)" value={euro(mean, 1)} note="per MWh" />
      <Figure label="Highest hour (P50)" value={euro(high.q50)} note={`at ${high.label}`} />
      <Figure label="Lowest hour (P50)" value={euro(low.q50)} note={`at ${low.label}`} />
      {metrics && plan.pnl !== null ? (
        <>
          <Figure label="Realised profit" value={euro(plan.pnl)} note={`${euro(plan.expected_pnl)} expected`} />
          <Figure label="Mean absolute error" value={number(metrics.mae, 1)} note="EUR/MWh" />
          <Figure label="Inside the 80% band" value={`${metrics.hours_covered}/${metrics.n_hours}`} note="hours" />
        </>
      ) : (
        <>
          <Figure label="Expected profit" value={euro(plan.expected_pnl)} note={choice === "cvar" ? "CVaR schedule" : "LP schedule"} />
          <Figure label="Worst 10% of scenarios" value={euro(plan.bad_case_pnl)} note="average profit" />
          <Figure label="Cycles" value={number(plan.cycles, 2)} note="full charge equivalents" />
        </>
      )}
    </section>
  );
}

function NegativeAlert({ hours }: { hours: Hour[] }) {
  const risky = hours.filter((hour) => hour.p_negative >= ALERT_LEVEL);
  if (!risky.length) return null;
  const top = risky.reduce((best, hour) => (hour.p_negative > best.p_negative ? hour : best));
  return (
    <p role="alert" className="flex items-start gap-3 rounded-xl border border-warn/40 bg-card px-5 py-3.5 text-sm leading-relaxed">
      <TriangleAlert size={18} aria-hidden className="mt-0.5 shrink-0 text-warn" />
      <span>
        <span className="font-semibold">Negative-price alert.</span> {risky.length} {risky.length === 1 ? "hour has" : "hours have"}{" "}
        at least a {percent(ALERT_LEVEL)} chance of clearing below zero. The highest is {percent(top.p_negative)} at {top.label}.
      </span>
    </p>
  );
}
