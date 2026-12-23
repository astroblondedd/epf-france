import type { PlanName } from "./types";

const MINUS = "−";
const withMinus = (text: string) => text.replace("-", MINUS);

export const PLAN_NAMES: Record<PlanName, string> = {
  cvar: "CVaR",
  lp: "LP",
  tou: "Fixed schedule",
  oracle: "Perfect foresight",
};
export const PLANS: PlanName[] = ["cvar", "lp", "tou", "oracle"];

export const number = (value: number, digits = 0) =>
  withMinus((Object.is(Math.round(value * 10 ** digits), -0) ? 0 : value).toLocaleString("en-GB", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }));

export const euro = (value: number, digits = 0) => {
  const rounded = number(Math.abs(value), digits);
  return `${value < 0 && /[1-9]/.test(rounded) ? MINUS : ""}€${rounded}`;
};

export const signedEuro = (value: number) => (Math.round(value) > 0 ? `+${euro(value)}` : euro(value));

export const compactEuro = (value: number) =>
  Math.abs(value) >= 1e6 ? `${euro(value / 1e6, 2)}M` : Math.abs(value) >= 1e4 ? `${euro(value / 1e3)}K` : euro(value);

export const percent = (share: number, digits = 0) => `${number(share * 100, digits)}%`;

/** Delivery dates are plain calendar days, so they are formatted in UTC to avoid shifting. */
export function dayName(iso: string, style: "long" | "short" = "long"): string {
  const options: Intl.DateTimeFormatOptions =
    style === "long"
      ? { weekday: "long", day: "numeric", month: "long", year: "numeric" }
      : { day: "numeric", month: "short", year: "numeric" };
  return new Intl.DateTimeFormat("en-GB", { ...options, timeZone: "UTC" }).format(new Date(`${iso}T00:00Z`));
}

export function parisTime(iso: string, withDate = false): string {
  return new Intl.DateTimeFormat("en-GB", {
    ...(withDate && { day: "numeric", month: "short" }),
    hour: "2-digit",
    minute: "2-digit",
    timeZone: "Europe/Paris",
  }).format(new Date(iso));
}

export function shiftDay(iso: string, days: number): string {
  const date = new Date(`${iso}T00:00Z`);
  date.setUTCDate(date.getUTCDate() + days);
  return date.toISOString().slice(0, 10);
}

/** Round axis steps: 1, 2 or 5 times a power of ten. */
export function axisTicks(low: number, high: number, count: number): number[] {
  const raw = (high - low) / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((k) => k * power).find((candidate) => candidate >= raw)!;
  const first = Math.floor(low / step);
  return Array.from({ length: Math.ceil(high / step) - first + 1 }, (_, index) => (first + index) * step);
}
