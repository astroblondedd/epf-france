import { useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useJson } from "../api";
import { AXIS, Figure, Hint, Legend, Notice, Panel, Switcher } from "../components/Panel";
import { axisTicks, compactEuro, dayName, euro, number, parisTime, percent, PLAN_NAMES, PLANS } from "../format";
import type { PendingDay, RecordDay, TrackRecordData } from "../types";

const PAGE_SIZE = 20;
type View = "auto" | "backtest";

export default function TrackRecord() {
  const [view, setView] = useState<View>("auto");
  const { data, failed } = useJson<TrackRecordData>(`/api/track-record${view === "backtest" ? "?view=backtest" : ""}`);
  if (failed && !data) return <Notice>The track record could not be loaded. Reload the page to try again.</Notice>;
  if (!data) return <Notice>Loading the track record.</Notice>;
  const live = data.mode === "live";
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <Status data={data} />
        {data.has_live && (
          <div className="text-xs text-soft">
            <Switcher label="Record" value={view} options={[["auto", "Live"], ["backtest", "Backtest"]]} onChange={setView} />
          </div>
        )}
      </div>
      <Summary data={data} />
      {data.pending.length > 0 && <Pending days={data.pending} />}
      <CumulativeProfit days={data.days} live={live} />
      <Coverage days={data.days} window={data.rolling_days} />
      <Audit key={data.mode} days={data.days} live={live} />
    </div>
  );
}

function Status({ data }: { data: TrackRecordData }) {
  if (data.mode === "live") {
    return (
      <div className="max-w-3xl text-sm leading-relaxed text-soft">
        <p>
          <span className="font-semibold text-ink">Live record.</span> Every forecast below was stored before 12:00 Paris
          time on the day before delivery. The database refuses later forecasts and any change to a stored one.
        </p>
        {data.missed.length > 0 && (
          <p className="mt-1">
            No forecast was locked for {data.missed.length} {data.missed.length === 1 ? "day" : "days"}:{" "}
            {data.missed.slice(-5).map((day) => dayName(day, "short")).join(", ")}
            {data.missed.length > 5 && " and earlier"}.
          </p>
        )}
      </div>
    );
  }
  return (
    <div className="max-w-3xl rounded-xl border border-warn/50 bg-card px-5 py-4 text-sm">
      <p className="font-semibold">Backtest 2024–2026: these days were not locked live</p>
      <p className="mt-1 leading-relaxed text-soft">
        {data.has_live
          ? "Each forecast was computed afterwards, using only data available before that day's auction."
          : "No locked day has been graded yet. Until then this page shows forecasts computed afterwards, using only data available before each auction. The live record replaces them after the first graded day."}
      </p>
    </div>
  );
}

function Summary({ data: { summary } }: { data: TrackRecordData }) {
  const share = (value: number | null) => (value === null ? "" : `${percent(value, 1)} of perfect foresight`);
  return (
    <section aria-label="Summary" className="grid grid-cols-2 gap-x-6 gap-y-5 rounded-xl bg-card p-5 sm:grid-cols-3 lg:grid-cols-6">
      <Figure label="Days graded" value={number(summary.days)} note={`${number(summary.hours)} hours`} />
      <Figure label="CVaR profit" value={euro(summary.pnl.cvar)} note={share(summary.share_of_oracle.cvar)} />
      <Figure label="LP profit" value={euro(summary.pnl.lp)} note={share(summary.share_of_oracle.lp)} />
      <Figure label="Inside the 80% band" value={percent(summary.coverage_80, 1)} note="target 80%" />
      <Figure label="Mean absolute error" value={number(summary.mae, 1)} note="EUR/MWh" />
      <Figure label="CRPS" value={number(summary.crps, 1)} note={`pinball loss ${number(summary.pinball, 2)}`} />
    </section>
  );
}

function Pending({ days }: { days: PendingDay[] }) {
  return (
    <Panel title="Locked, waiting for prices">
      <ul className="divide-y divide-line text-sm">
        {days.map((day) => (
          <li key={day.delivery_date} className="flex flex-wrap justify-between gap-x-6 gap-y-1 py-2 first:pt-0 last:pb-0">
            <span className="font-semibold">{dayName(day.delivery_date)}</span>
            <span className="text-soft">
              Locked {parisTime(day.locked_at, true)}, fingerprint{" "}
              <span title={day.payload_sha256} className="tabular-nums">{day.payload_sha256.slice(0, 10)}</span>
            </span>
          </li>
        ))}
      </ul>
    </Panel>
  );
}

const time = (day: RecordDay) => Date.parse(`${day.delivery_date}T00:00Z`);

function dateAxis(days: RecordDay[]) {
  const span = (time(days[days.length - 1]) - time(days[0])) / 86_400_000;
  const format = new Intl.DateTimeFormat("en-GB", {
    timeZone: "UTC",
    ...(span > 200 ? { month: "short", year: "numeric" } : { day: "numeric", month: "short" }),
  });
  const quarters = days
    .filter((day) => span > 200 && /-(01|05|09)-01$/.test(day.delivery_date))
    .map(time);
  return {
    dataKey: "t",
    type: "number" as const,
    scale: "time" as const,
    domain: ["dataMin", "dataMax"] as [string, string],
    ticks: quarters.length ? quarters : undefined,
    tickFormatter: (t: number) => format.format(t),
    minTickGap: 40,
    ...AXIS,
  };
}

function CumulativeProfit({ days, live }: { days: RecordDay[]; live: boolean }) {
  const rows = days.map((day) => ({ ...day, t: time(day) }));
  const dots = days.length === 1;
  const values = rows.flatMap((row) => PLANS.map((name) => row[`cum_${name}`]));
  const [low, high] = [Math.min(0, ...values), Math.max(1, ...values)];
  // A small early loss should not add an empty step below zero.
  const ticks = axisTicks(low > -0.05 * high ? 0 : low, high, 5);
  const last = rows[rows.length - 1];
  const together = rows.length > 1 && Math.abs(last.cum_cvar - last.cum_lp) < 0.02 * high;
  return (
    <Panel
      title={`Cumulative battery profit, ${live ? "live" : "backtest"}`}
      aside={<Legend items={PLANS.map((name) => ({ name: PLAN_NAMES[name], colour: `var(--color-${name})` }))} />}
    >
      <p className="mb-1 text-xs text-soft">EUR, 10 MW / 20 MWh battery, on auction prices after losses and wear.{together && " The CVaR and LP lines almost coincide."}</p>
      <div className="h-80" role="img" aria-label="Cumulative profit by strategy. Daily values are in the table below.">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={rows} syncId="record" margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
            <CartesianGrid stroke="var(--color-line)" strokeOpacity={0.7} vertical={false} />
            <XAxis {...dateAxis(days)} />
            <YAxis width={56} domain={[ticks[0], ticks[ticks.length - 1]]} ticks={ticks} allowDataOverflow tickFormatter={compactEuro} {...AXIS} axisLine={false} />
            <Tooltip
              cursor={{ stroke: "var(--color-soft)" }}
              isAnimationActive={false}
              content={({ active, payload }) =>
                active && payload?.length ? (
                  <Hint
                    title={dayName((payload[0].payload as RecordDay).delivery_date, "short")}
                    rows={PLANS.map((name) => ({
                      name: PLAN_NAMES[name],
                      value: euro((payload[0].payload as RecordDay)[`cum_${name}`]),
                      colour: `var(--color-${name})`,
                    }))}
                  />
                ) : null
              }
            />
            {[...PLANS].reverse().map((name) => (
              <Line
                key={name}
                dataKey={`cum_${name}`}
                type="linear"
                stroke={`var(--color-${name})`}
                strokeWidth={2}
                dot={dots}
                activeDot={{ r: 4, stroke: "var(--color-card)", strokeWidth: 2 }}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Panel>
  );
}

function Coverage({ days, window }: { days: RecordDay[]; window: number }) {
  // The first few windows hold too few days to say anything.
  const kept = days.length > 2 * window ? days.slice(window - 1) : days;
  const rows = kept.map((day) => ({ ...day, t: time(day) }));
  const lowest = Math.min(6, Math.floor(Math.min(...kept.map((day) => day.rolling_coverage)) * 10));
  const step = lowest < 4 ? 2 : 1;
  const ticks = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0].filter((k) => k % step === 0 && k >= lowest - (lowest % step)).reverse().map((k) => k / 10);
  return (
    <Panel
      title="Share of hours inside the 80% band"
      aside={
        <Legend
          items={[
            { name: `Last ${window} days`, colour: "var(--color-forecast)" },
            { name: "Target 80%", colour: "var(--color-soft)", shape: "dashed" },
          ]}
        />
      }
    >
      <div className="h-56" role="img" aria-label="Rolling coverage of the 80% band. Daily values are in the table below.">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
            <CartesianGrid stroke="var(--color-line)" strokeOpacity={0.7} vertical={false} />
            <XAxis {...dateAxis(kept)} />
            <YAxis
              width={56}
              domain={[ticks[0], 1]}
              ticks={ticks}
              tickFormatter={(value: number) => percent(value)}
              {...AXIS}
              axisLine={false}
            />
            <ReferenceLine
              y={0.8}
              stroke="var(--color-soft)"
              strokeWidth={1.5}
              strokeDasharray="6 4"
            />
            <Tooltip
              cursor={{ stroke: "var(--color-soft)" }}
              isAnimationActive={false}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const day = payload[0].payload as RecordDay;
                return (
                  <Hint
                    title={dayName(day.delivery_date, "short")}
                    rows={[
                      { name: `Last ${day.rolling_days} days`, value: percent(day.rolling_coverage, 1), colour: "var(--color-forecast)" },
                      { name: "This day", value: `${day.hours_covered}/${day.n_hours} hours` },
                    ]}
                  />
                );
              }}
            />
            <Line dataKey="rolling_coverage" type="linear" stroke="var(--color-forecast)" strokeWidth={2} dot={rows.length === 1} activeDot={{ r: 4, stroke: "var(--color-card)", strokeWidth: 2 }} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Panel>
  );
}

function Audit({ days, live }: { days: RecordDay[]; live: boolean }) {
  const [page, setPage] = useState(0);
  const newest = [...days].reverse();
  const pages = Math.ceil(newest.length / PAGE_SIZE);
  const shown = newest.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  const button = "rounded-lg border border-line px-3 py-1.5 hover:bg-raised disabled:opacity-40";
  return (
    <Panel title="Day by day" aside="Profits in EUR">
      <div className="overflow-x-auto">
        <table className="w-full min-w-208 text-sm tabular-nums">
          <thead className="text-xs text-soft">
            <tr className="[&>th]:pb-2 [&>th]:text-right [&>th]:font-normal">
              <th className="!text-left">Delivery day</th>
              {live && <th className="!text-left">Locked (Paris)</th>}
              <th>MAE</th>
              <th>Pinball</th>
              <th>CRPS</th>
              <th>In band</th>
              {PLANS.map((name) => (
                <th key={name}>{PLAN_NAMES[name]}</th>
              ))}
              {live && <th>Fingerprint</th>}
            </tr>
          </thead>
          <tbody>
            {shown.map((day) => (
              <tr key={day.delivery_date} className="border-t border-line [&>td]:py-2 [&>td]:text-right">
                <td className="!text-left">
                  {live ? (
                    dayName(day.delivery_date, "short")
                  ) : (
                    <a href={`#replay/${day.delivery_date}`} className="underline decoration-line underline-offset-4 hover:decoration-ink">
                      {dayName(day.delivery_date, "short")}
                    </a>
                  )}
                </td>
                {live && <td className="!text-left text-soft">{parisTime(day.locked_at!, true)}</td>}
                <td>{number(day.mae, 1)}</td>
                <td>{number(day.pinball, 2)}</td>
                <td>{number(day.crps, 2)}</td>
                <td>
                  {day.hours_covered}/{day.n_hours}
                </td>
                {PLANS.map((name) => (
                  <td key={name} className={name === "cvar" ? "font-semibold" : ""}>
                    {number(day[`pnl_${name}`])}
                  </td>
                ))}
                {live && (
                  <td className="text-soft" title={day.payload_sha256}>
                    {day.payload_sha256!.slice(0, 10)}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {pages > 1 && (
        <div className="mt-4 flex items-center justify-between text-sm">
          <button type="button" className={button} disabled={page === 0} onClick={() => setPage(page - 1)}>
            Newer
          </button>
          <span className="text-xs text-soft">
            Page {page + 1} of {pages}
          </span>
          <button type="button" className={button} disabled={page === pages - 1} onClick={() => setPage(page + 1)}>
            Older
          </button>
        </div>
      )}
    </Panel>
  );
}
