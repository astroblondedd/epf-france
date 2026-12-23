import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { number } from "../format";
import type { Hour, Plan } from "../types";
import { PLOT } from "./FanChart";
import { AXIS, Hint, Legend } from "./Panel";

interface Props {
  hours: Hour[];
  plan: Plan;
  powerMw: number;
  /** Charge level of the default battery, drawn behind for comparison. */
  reference?: number[];
}

export function DispatchChart({ hours, plan, powerMw, reference }: Props) {
  const rows = hours.map((hour, index) => ({
    index,
    label: hour.label,
    charge: -plan.charge[index],
    discharge: plan.discharge[index],
    soc: plan.soc_pct[index + 1],
    reference: reference?.[index + 1],
  }));
  return (
    <>
      <div className="mb-1 flex flex-wrap justify-between gap-x-4 gap-y-1 text-xs text-soft">
        <Legend
          items={[
            { name: "Discharge", colour: "var(--color-discharge)", shape: "box" },
            { name: "Charge", colour: "var(--color-charge)", shape: "box" },
            { name: "State of charge", colour: "var(--color-ink)" },
            ...(reference ? [{ name: "Default battery", colour: "var(--color-soft)", shape: "dashed" as const }] : []),
          ]}
        />
        <span>MW (left), state of charge at the end of the hour in % (right)</span>
      </div>
      <div className="h-64 shrink-0 grow" role="img" aria-label={`Battery schedule with ${number(plan.cycles, 2)} cycles. Hourly values are in the table below.`}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={rows} syncId="hours" stackOffset="sign" margin={{ top: 8, right: 0, bottom: 0, left: 0 }}>
            <CartesianGrid stroke="var(--color-line)" strokeOpacity={0.7} vertical={false} />
            <XAxis
              dataKey="index"
              scale="band"
              tickFormatter={(index: number) => rows[index]?.label ?? ""}
              interval="equidistantPreserveStart"
              minTickGap={18}
              {...AXIS}
            />
            {/* −P..P and 0..100% are divided alike, so both scales share the same gridlines. */}
            <YAxis
              yAxisId="power"
              width={PLOT.left}
              domain={[-powerMw, powerMw]}
              ticks={[-1, -0.5, 0, 0.5, 1].map((share) => share * powerMw)}
              tickFormatter={(v: number) => number(v, Number.isInteger(powerMw / 2) ? 0 : 1)}
              {...AXIS}
              axisLine={false}
            />
            <YAxis
              yAxisId="soc"
              orientation="right"
              width={PLOT.right}
              domain={[0, 100]}
              ticks={[0, 25, 50, 75, 100]}
              tickFormatter={(v: number) => `${v}%`}
              {...AXIS}
              axisLine={false}
            />
            <ReferenceLine yAxisId="power" y={0} stroke="var(--color-soft)" strokeOpacity={0.6} />
            <Bar yAxisId="power" dataKey="discharge" stackId="flow" fill="var(--color-discharge)" maxBarSize={24} radius={[4, 4, 0, 0]} isAnimationActive={false} />
            <Bar yAxisId="power" dataKey="charge" stackId="flow" fill="var(--color-charge)" maxBarSize={24} radius={[4, 4, 0, 0]} isAnimationActive={false} />
            {reference && (
              <Line yAxisId="soc" dataKey="reference" type="linear" stroke="var(--color-soft)" strokeWidth={1.5} strokeDasharray="5 4" dot={false} activeDot={false} isAnimationActive={false} />
            )}
            <Line yAxisId="soc" dataKey="soc" type="linear" stroke="var(--color-ink)" strokeWidth={2} dot={false} activeDot={{ r: 4, stroke: "var(--color-card)", strokeWidth: 2 }} isAnimationActive={false} />
            <Tooltip
              cursor={{ fill: "var(--color-raised)", fillOpacity: 0.6 }}
              isAnimationActive={false}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const row = payload[0].payload as (typeof rows)[number];
                return (
                  <Hint
                    title={row.label}
                    rows={[
                      { name: "Discharge", value: `${number(row.discharge, 1)} MW`, colour: "var(--color-discharge)" },
                      { name: "Charge", value: `${number(-row.charge, 1)} MW`, colour: "var(--color-charge)" },
                      { name: "Charge level", value: `${number(row.soc)}%`, colour: "var(--color-ink)" },
                      ...(row.reference !== undefined
                        ? [{ name: "Default battery", value: `${number(row.reference)}%`, colour: "var(--color-soft)" }]
                        : []),
                    ]}
                  />
                );
              }}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}
