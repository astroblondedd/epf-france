import { ChevronLeft, ChevronRight, RotateCcw } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useHash } from "../App";
import { useJson, useWhatIf } from "../api";
import { DispatchChart } from "../components/DispatchChart";
import { FanChart } from "../components/FanChart";
import { HourlyTable } from "../components/HourlyTable";
import { Notice, Panel, Switcher } from "../components/Panel";
import { PlanTable } from "../components/PlanTable";
import { dayName, number, percent, shiftDay } from "../format";
import type { BatteryParams, Calendar, Day } from "../types";

interface Control {
  key: keyof BatteryParams;
  name: string;
  min: number;
  max: number;
  step: number;
  show: (value: number) => string;
}

const CONTROLS: Control[] = [
  { key: "power_mw", name: "Power", min: 1, max: 50, step: 1, show: (v) => `${number(v)} MW` },
  { key: "energy_mwh", name: "Capacity", min: 2, max: 100, step: 1, show: (v) => `${number(v)} MWh` },
  { key: "round_trip_eff", name: "Round-trip efficiency", min: 0.7, max: 0.98, step: 0.01, show: (v) => percent(v) },
  { key: "degradation_eur_per_mwh", name: "Wear cost", min: 0, max: 30, step: 0.5, show: (v) => `€${number(v, 1)}/MWh` },
  { key: "risk_lambda", name: "Risk weight λ", min: 0, max: 2, step: 0.05, show: (v) => number(v, 2) },
];
const pick = (battery: BatteryParams) => Object.fromEntries(CONTROLS.map(({ key }) => [key, battery[key]])) as unknown as BatteryParams;

export default function Replay() {
  const { data: calendar, failed } = useJson<Calendar>("/api/calendar");
  if (failed) return <Notice>The replay could not be loaded. Reload the page to try again.</Notice>;
  if (!calendar) return <Notice>Loading the replay.</Notice>;
  return <Player calendar={calendar} />;
}

function Player({ calendar }: { calendar: Calendar }) {
  const defaults = useMemo(() => pick(calendar.battery), [calendar]);
  const asked = useHash().split("/")[1];
  const date = asked && asked >= calendar.first && asked <= calendar.last ? asked : calendar.presets[0].date;
  const go = (day: string) => {
    if (day >= calendar.first && day <= calendar.last) window.location.replace(`#replay/${day}`);
  };

  const [battery, setBattery] = useState(defaults);
  const [choice, setChoice] = useState<"cvar" | "lp">("cvar");
  const { data: day, failed, loading } = useJson<Day>(`/api/days/${date}`);
  const { result, failed: solveFailed, busy } = useWhatIf(date, battery);
  const preset = calendar.presets.find((item) => item.date === date);
  const changed = CONTROLS.some(({ key }) => battery[key] !== defaults[key]);
  // The solver's answer is used only once it matches the day on screen.
  const solved = result && day && result.delivery_date === day.delivery_date ? result : null;
  const plans = solved?.plans ?? day?.plans;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        {calendar.presets.map((item) => (
          <button
            key={item.date}
            type="button"
            aria-pressed={item.date === date}
            onClick={() => go(item.date)}
            className={`rounded-lg border px-3.5 py-2 text-sm transition-colors ${
              item.date === date ? "border-ink bg-raised font-semibold" : "border-line bg-card text-soft hover:text-ink"
            }`}
          >
            {item.name}
          </button>
        ))}
      </div>
      <div className="flex flex-wrap items-end justify-between gap-4 pt-1">
        <div>
          <h1 className="font-figure text-4xl font-semibold leading-none sm:text-5xl">{dayName(date)}</h1>
          <p className="mt-2 max-w-3xl text-sm leading-relaxed text-soft">
            {preset?.note ?? "Backtest day. The forecast used only data available before that day's auction."}
          </p>
        </div>
        <DatePicker date={date} first={calendar.first} last={calendar.last} go={go} />
      </div>

      {failed || solveFailed ? <Notice>This day could not be solved. Change a slider or pick another day to try again.</Notice> : null}
      {day && plans && (
        <div className={`space-y-4 transition-opacity ${loading ? "opacity-60" : ""}`}>
          <FanChart hours={day.hours} title="Forecast against the auction" />
          <div className="grid gap-4 lg:grid-cols-[5fr_3fr]">
            <Panel
              title="Battery schedule"
              aside={<Switcher label="Strategy" value={choice} options={[["cvar", "CVaR"], ["lp", "LP"]]} onChange={setChoice} />}
            >
              <DispatchChart
                hours={day.hours}
                plan={plans[choice]}
                powerMw={solved?.battery.power_mw ?? day.battery.power_mw}
                reference={changed ? day.plans[choice].soc_pct : undefined}
              />
            </Panel>
            <Panel
              title="Battery"
              aside={
                <button
                  type="button"
                  disabled={!changed}
                  onClick={() => setBattery(defaults)}
                  className="flex items-center gap-1.5 hover:text-ink disabled:invisible"
                >
                  <RotateCcw size={13} aria-hidden /> Reset
                </button>
              }
            >
              <div className="space-y-3.5">
                {CONTROLS.map((control) => (
                  <Slider
                    key={control.key}
                    control={control}
                    value={battery[control.key]}
                    onChange={(value) => setBattery({ ...battery, [control.key]: value })}
                  />
                ))}
              </div>
              <p className="mt-4 text-xs leading-relaxed text-soft">
                λ only affects the CVaR schedule. The charge level stays between 10% and 90% and ends the day at 50%.
              </p>
            </Panel>
          </div>
          <Panel title="Profit by strategy" aside={busy ? "Solving" : changed ? "Your battery" : "Default battery"}>
            <PlanTable plans={plans} baseline={changed && solved ? solved.baseline : undefined} />
          </Panel>
          <HourlyTable hours={day.hours} plan={plans[choice]} />
        </div>
      )}
    </div>
  );
}

function Slider({ control, value, onChange }: { control: Control; value: number; onChange: (value: number) => void }) {
  const { name, min, max, step, show } = control;
  return (
    <label className="block text-sm">
      <span className="flex items-baseline justify-between">
        <span className="text-soft">{name}</span>
        <span className="font-figure text-xl font-semibold leading-none">{show(value)}</span>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={show(value)}
        onChange={(event) => onChange(Number(event.target.value))}
        className="mt-1.5 block w-full"
      />
    </label>
  );
}

interface DatePickerProps {
  date: string;
  first: string;
  last: string;
  go: (day: string) => void;
}

function DatePicker({ date, first, last, go }: DatePickerProps) {
  const [draft, setDraft] = useState(date);
  useEffect(() => setDraft(date), [date]);
  const step = "grid size-9 place-items-center rounded-lg border border-line bg-card hover:bg-raised disabled:opacity-40";
  return (
    <div className="flex items-center gap-2">
      <button type="button" aria-label="Previous day" disabled={date <= first} onClick={() => go(shiftDay(date, -1))} className={step}>
        <ChevronLeft size={16} aria-hidden />
      </button>
      <input
        type="date"
        aria-label="Delivery day"
        value={draft}
        min={first}
        max={last}
        onChange={(event) => {
          setDraft(event.target.value);
          if (event.target.value) go(event.target.value);
        }}
        className="h-9 rounded-lg border border-line bg-card px-3 text-sm tabular-nums"
      />
      <button type="button" aria-label="Next day" disabled={date >= last} onClick={() => go(shiftDay(date, 1))} className={step}>
        <ChevronRight size={16} aria-hidden />
      </button>
    </div>
  );
}
