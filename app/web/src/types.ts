export type PlanName = "cvar" | "lp" | "tou" | "oracle";

export interface Hour {
  utc: string;
  label: string;
  hour_local: number;
  q10: number;
  q25: number;
  q50: number;
  q75: number;
  q90: number;
  p_negative: number;
  actual: number | null;
}

export interface Plan {
  charge: number[];
  discharge: number[];
  /** One more entry than there are hours: the level before each hour, then the final level. */
  soc_pct: number[];
  expected_pnl: number;
  bad_case_pnl: number;
  cycles: number;
  pnl: number | null;
}

export type Plans = Record<Exclude<PlanName, "oracle">, Plan> & { oracle?: Plan };

export interface BatteryParams {
  power_mw: number;
  energy_mwh: number;
  round_trip_eff: number;
  degradation_eur_per_mwh: number;
  risk_lambda: number;
}

export interface DayMetrics {
  n_hours: number;
  hours_covered: number;
  mae: number;
  pinball: number;
  crps: number;
  coverage_80: number;
}

export interface Day {
  delivery_date: string;
  status: "locked" | "graded" | "backtest";
  model_version: string;
  locked_at: string | null;
  graded_at: string | null;
  sha256: string | null;
  hash_ok: boolean | null;
  battery: BatteryParams;
  hours: Hour[];
  metrics: DayMetrics | null;
  plans: Plans;
}

export interface Auction {
  now: string;
  next_delivery_date: string;
  gate_closure: string;
}

export interface Preset {
  date: string;
  name: string;
  kind: "negative" | "spike" | "duck" | "rule";
  note: string;
}

export interface Calendar {
  first: string;
  last: string;
  presets: Preset[];
  battery: BatteryParams;
}

export interface WhatIfResult {
  delivery_date: string;
  battery: BatteryParams;
  plans: Plans;
  baseline: Partial<Record<PlanName, Pick<Plan, "pnl" | "expected_pnl" | "bad_case_pnl" | "cycles">>>;
}

type PerPlan<Prefix extends string> = Record<`${Prefix}_${PlanName}`, number>;

export interface RecordDay extends DayMetrics, PerPlan<"pnl">, PerPlan<"cum"> {
  delivery_date: string;
  rolling_coverage: number;
  rolling_days: number;
  locked_at?: string;
  payload_sha256?: string;
}

export interface PendingDay {
  delivery_date: string;
  locked_at: string;
  model_version: string;
  payload_sha256: string;
}

export interface TrackRecordData {
  mode: "live" | "backtest";
  has_live: boolean;
  summary: {
    days: number;
    hours: number;
    mae: number;
    pinball: number;
    crps: number;
    coverage_80: number;
    pnl: Record<PlanName, number>;
    share_of_oracle: Record<PlanName, number | null>;
  };
  days: RecordDay[];
  pending: PendingDay[];
  missed: string[];
  rolling_days: number;
}

type Row = Record<string, string & number>;

export interface MethodologyData {
  tables: Record<string, Row[]>;
  negative_prices: { year: number; hours: number; negative: number; min: number; max: number; mean: number }[];
  leakage: { result: string; values_checked: number };
  model_version: string;
}
