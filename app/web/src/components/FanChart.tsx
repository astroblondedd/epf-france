import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { axisTicks, number, percent } from "../format";
import type { Hour } from "../types";
import { AXIS, Hint, Legend, type LegendItem, Panel } from "./Panel";

/** Both hourly charts share these, so their hours line up. */
export const PLOT = { left: 48, right: 40 };
const FORECAST = "var(--color-forecast)";
const ACTUAL = "var(--color-ink)";

export function FanChart({ hours, title = "Price forecast" }: { hours: Hour[]; title?: string }) {
  const settled = hours.some((hour) => hour.actual !== null);
  const rows = hours.map((hour, index) => ({ ...hour, index, band80: [hour.q10, hour.q90], band50: [hour.q25, hour.q75] }));
  const shown = (hour: Hour) => (settled ? hour.actual! : hour.q50);
  const extremes = [Math.max, Math.min].map((pick) => {
    const value = pick(...hours.map(shown));
    return { value, index: hours.findIndex((hour) => shown(hour) === value) };
  });
  const values = hours.flatMap((hour) => [hour.q10, hour.q90, 0, ...(settled ? [hour.actual!] : [])]);
  const ticks = axisTicks(Math.min(...values), Math.max(...values), 5);
  const legend: LegendItem[] = [
    { name: "80% band (P10–P90)", colour: FORECAST, shape: "wash" },
    { name: "Median forecast (P50)", colour: FORECAST },
    ...(settled ? [{ name: "Auction price", colour: ACTUAL }] : []),
  ];
  return (
    <Panel title={title} aside={<Legend items={legend} />}>
      <p className="mb-1 text-xs text-soft">EUR/MWh, by delivery hour in Paris time</p>
      <div className="h-80" role="img" aria-label={describe(hours, settled)}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={rows} syncId="hours" margin={{ top: 22, right: PLOT.right, bottom: 0, left: 0 }}>
            <CartesianGrid stroke="var(--color-line)" strokeOpacity={0.7} vertical={false} />
            <XAxis
              dataKey="index"
              scale="band"
              tickFormatter={(index: number) => rows[index]?.label ?? ""}
              interval="equidistantPreserveStart"
              minTickGap={18}
              {...AXIS}
            />
            <YAxis width={PLOT.left} domain={[ticks[0], ticks[ticks.length - 1]]} ticks={ticks} tickFormatter={(v: number) => number(v)} {...AXIS} axisLine={false} />
            <ReferenceLine y={0} stroke="var(--color-soft)" strokeOpacity={0.6} />
            <Area dataKey="band80" type="monotone" stroke="none" fill={FORECAST} fillOpacity={0.16} isAnimationActive={false} activeDot={false} />
            <Area dataKey="band50" type="monotone" stroke="none" fill={FORECAST} fillOpacity={0.2} isAnimationActive={false} activeDot={false} />
            <Line dataKey="q50" type="monotone" stroke={FORECAST} strokeWidth={2} dot={false} activeDot={{ r: 4, stroke: "var(--color-card)", strokeWidth: 2 }} isAnimationActive={false} />
            {settled && (
              <Line dataKey="actual" type="monotone" stroke={ACTUAL} strokeWidth={2} dot={false} activeDot={{ r: 4, stroke: "var(--color-card)", strokeWidth: 2 }} isAnimationActive={false} />
            )}
            {extremes.map(({ value, index }, position) => (
              <ReferenceDot
                key={position}
                x={index}
                y={value}
                r={4}
                fill={settled ? ACTUAL : FORECAST}
                stroke="var(--color-card)"
                strokeWidth={2}
                label={{ value: number(value), position: position ? "bottom" : "top", fill: "var(--color-ink)", fontSize: 12, fontWeight: 600 }}
              />
            ))}
            <Tooltip
              cursor={{ stroke: "var(--color-soft)", strokeWidth: 1 }}
              isAnimationActive={false}
              content={({ active, payload }) => (active && payload?.length ? <HourHint hour={payload[0].payload as Hour} /> : null)}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <NegativeStrip hours={hours} />
    </Panel>
  );
}

function HourHint({ hour }: { hour: Hour }) {
  return (
    <Hint
      title={`${hour.label}, EUR/MWh`}
      rows={[
        ...(hour.actual !== null ? [{ name: "Auction price", value: number(hour.actual, 1), colour: ACTUAL }] : []),
        { name: "P50", value: number(hour.q50, 1), colour: FORECAST },
        { name: "P25 to P75", value: `${number(hour.q25, 1)} to ${number(hour.q75, 1)}` },
        { name: "P10 to P90", value: `${number(hour.q10, 1)} to ${number(hour.q90, 1)}` },
        { name: "Chance below zero", value: percent(hour.p_negative) },
      ]}
    />
  );
}

/** One cell per hour: the darker the cell, the smaller the chance of a negative price. */
function NegativeStrip({ hours }: { hours: Hour[] }) {
  return (
    <div className="mt-3">
      <div className="flex gap-0.5" style={{ paddingLeft: PLOT.left, paddingRight: PLOT.right }}>
        {hours.map((hour, index) => (
          <div
            key={index}
            title={`${hour.label}: ${percent(hour.p_negative)} chance of a negative price`}
            className="grid h-5 min-w-0 flex-1 place-items-center rounded-[3px] bg-raised text-[10px] font-semibold tabular-nums"
            style={{ backgroundImage: `linear-gradient(${negativeTint(hour.p_negative)} 0 0)` }}
          >
            <span className="hidden md:inline">{hour.p_negative >= 0.2 ? number(hour.p_negative * 100) : ""}</span>
          </div>
        ))}
      </div>
      <p className="mt-1.5 text-xs text-soft" style={{ paddingLeft: PLOT.left }}>
        Chance of a negative price, in % (labelled from 20%)
      </p>
    </div>
  );
}

const negativeTint = (share: number) => `color-mix(in oklab, var(--color-negative) ${Math.round(share * 90)}%, transparent)`;

function describe(hours: Hour[], settled: boolean): string {
  const values = hours.map((hour) => (settled ? hour.actual! : hour.q50));
  return `${settled ? "Auction price" : "Median forecast"} from ${number(Math.min(...values))} to ${number(Math.max(...values))} EUR/MWh. Hourly values are in the table below.`;
}
