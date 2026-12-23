import type { ReactNode } from "react";

interface Props {
  title: string;
  aside?: ReactNode;
  className?: string;
  children: ReactNode;
}

export function Panel({ title, aside, className = "", children }: Props) {
  return (
    <section className={`flex min-w-0 flex-col rounded-xl bg-card p-5 ${className}`}>
      <header className="mb-4 flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <h2 className="text-[15px] font-semibold">{title}</h2>
        {aside && <div className="text-xs text-soft">{aside}</div>}
      </header>
      {children}
    </section>
  );
}

export function Notice({ children }: { children: ReactNode }) {
  return (
    <p role="status" className="rounded-lg border border-line bg-raised px-4 py-2.5 text-sm text-soft">
      {children}
    </p>
  );
}

export interface LegendItem {
  name: string;
  colour: string;
  shape?: "line" | "dashed" | "box" | "wash";
}

export function Legend({ items }: { items: LegendItem[] }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1">
      {items.map(({ name, colour, shape = "line" }) => (
        <li key={name} className="flex items-center gap-1.5">
          <span
            aria-hidden
            className={
              shape === "line"
                ? "h-0.5 w-4 rounded-full"
                : shape === "dashed"
                  ? "h-0 w-4 border-t-2 border-dashed"
                  : `size-2.5 rounded-[3px] ${shape === "wash" ? "opacity-35" : ""}`
            }
            style={shape === "dashed" ? { borderColor: colour } : { background: colour }}
          />
          {name}
        </li>
      ))}
    </ul>
  );
}

export function Figure({ label, value, note }: { label: string; value: ReactNode; note?: ReactNode }) {
  return (
    <div className="min-w-0">
      <p className="text-xs text-soft">{label}</p>
      <p className="mt-1 font-figure text-3xl font-semibold leading-none">{value}</p>
      {note && <p className="mt-1.5 text-xs text-soft">{note}</p>}
    </div>
  );
}

interface SwitcherProps<T extends string> {
  label: string;
  value: T;
  options: [T, string][];
  onChange: (value: T) => void;
}

export function Switcher<T extends string>({ label, value, options, onChange }: SwitcherProps<T>) {
  return (
    <div role="group" aria-label={label} className="flex rounded-lg bg-raised p-0.5">
      {options.map(([key, name]) => (
        <button
          key={key}
          type="button"
          aria-pressed={value === key}
          onClick={() => onChange(key)}
          className={`rounded-md px-3 py-1 ${value === key ? "bg-line font-semibold text-ink" : "hover:text-ink"}`}
        >
          {name}
        </button>
      ))}
    </div>
  );
}

/** Tooltip body shared by every chart: values first, names second. */
export function Hint({ title, rows }: { title: string; rows: { name: string; value: string; colour?: string }[] }) {
  return (
    <div className="min-w-44 rounded-lg border border-line bg-raised px-3 py-2 text-xs shadow-xl">
      <p className="mb-1.5 font-semibold tabular-nums">{title}</p>
      {rows.map(({ name, value, colour }) => (
        <p key={name} className="flex items-center gap-2 leading-5">
          <span aria-hidden className="h-0.5 w-3 rounded-full" style={{ background: colour ?? "transparent" }} />
          <span className="flex-1 text-soft">{name}</span>
          <span className="font-medium tabular-nums">{value}</span>
        </p>
      ))}
    </div>
  );
}

export const AXIS = {
  tick: { fill: "var(--color-soft)", fontSize: 12 },
  stroke: "var(--color-line)",
  tickLine: false,
} as const;
