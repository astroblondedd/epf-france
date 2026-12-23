import { axisTicks, dayName, euro, number, parisTime, percent, PLAN_NAMES } from "./format";
import type { Day } from "./types";

const WIDTH = 1200;
const HEIGHT = 675;
const SCALE = 2;
const MARGIN = 48;
const PLOT = { left: 104, right: 846 };
const PRICE = { top: 176, bottom: 408 };
const POWER = { top: 462, bottom: 590 };
const SIDE = { left: 898, right: WIDTH - MARGIN };
const FIGURE = '"Barlow Condensed"';
const TEXT = '"Inter Variable", sans-serif';

const COLOURS = ["base", "card", "line", "ink", "soft", "forecast", "charge", "discharge", "warn"] as const;
type Colours = Record<(typeof COLOURS)[number], string>;
interface Pen {
  context: CanvasRenderingContext2D;
  colours: Colours;
}
interface TextOptions {
  size: number;
  colour?: string;
  align?: CanvasTextAlign;
  bold?: boolean;
  figure?: boolean;
}

/** Draw the shareable summary of one day. Everything on it comes from the day on screen. */
export async function renderDeskCard(day: Day, choice: "cvar" | "lp"): Promise<Blob> {
  await Promise.all([`600 40px ${FIGURE}`, `400 16px ${TEXT}`, `600 16px ${TEXT}`].map((font) => document.fonts.load(font)));
  const canvas = Object.assign(document.createElement("canvas"), { width: WIDTH * SCALE, height: HEIGHT * SCALE });
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Canvas is not available");
  context.scale(SCALE, SCALE);
  const style = getComputedStyle(document.documentElement);
  const colours = Object.fromEntries(COLOURS.map((name) => [name, style.getPropertyValue(`--color-${name}`).trim()])) as Colours;
  const pen = { context, colours };
  context.fillStyle = colours.base;
  context.fillRect(0, 0, WIDTH, HEIGHT);
  drawHeader(pen, day);
  drawPrices(pen, day);
  drawSchedule(pen, day, choice);
  drawSide(pen, day, choice);
  text(pen, "Data: Energy-Charts, RTE éCO2mix. Not trading advice.", MARGIN, HEIGHT - 26, { size: 13, colour: colours.soft });
  text(pen, day.sha256 ? `SHA-256 ${day.sha256.slice(0, 16)}` : day.model_version, WIDTH - MARGIN, HEIGHT - 26, {
    size: 13,
    colour: colours.soft,
    align: "right",
  });
  return new Promise((resolve, reject) =>
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("Export failed"))), "image/png"),
  );
}

function text({ context, colours }: Pen, value: string, x: number, y: number, options: TextOptions) {
  const { size, colour = colours.ink, align = "left", bold = false, figure = false } = options;
  context.font = `${bold || figure ? 600 : 400} ${size}px ${figure ? FIGURE : TEXT}`;
  context.fillStyle = colour;
  context.textAlign = align;
  context.fillText(value, x, y);
}

function drawHeader(pen: Pen, day: Day) {
  const { colours } = pen;
  text(pen, "French day-ahead power", MARGIN, 52, { size: 16, colour: colours.soft });
  text(pen, dayName(day.delivery_date), MARGIN, 104, { size: 52, figure: true });
  const status =
    day.status === "backtest" ? "Backtest preview, not locked live" : `Locked ${parisTime(day.locked_at!, true)} Paris, before the auction`;
  text(pen, status, WIDTH - MARGIN, 52, {
    size: 16,
    bold: true,
    align: "right",
    colour: day.status === "backtest" ? colours.warn : colours.ink,
  });
}

function gridline({ context, colours }: Pen, y: number, strong = false) {
  context.strokeStyle = strong ? colours.soft : colours.line;
  context.lineWidth = 1;
  context.beginPath();
  context.moveTo(PLOT.left, y);
  context.lineTo(PLOT.right, y);
  context.stroke();
}

function path(context: CanvasRenderingContext2D, points: [number, number][]) {
  context.beginPath();
  points.forEach(([x, y], index) => (index ? context.lineTo(x, y) : context.moveTo(x, y)));
}

function line({ context }: Pen, points: [number, number][], colour: string) {
  path(context, points);
  context.strokeStyle = colour;
  context.lineWidth = 2.5;
  context.lineJoin = "round";
  context.stroke();
}

function legend(pen: Pen, items: [string, string, "line" | "box" | "wash"][], y: number) {
  let x = PLOT.left;
  for (const [name, colour, shape] of items) {
    pen.context.globalAlpha = shape === "wash" ? 0.35 : 1;
    pen.context.fillStyle = colour;
    if (shape === "line") pen.context.fillRect(x, y - 6, 16, 2.5);
    else pen.context.fillRect(x + 2, y - 11, 11, 11);
    pen.context.globalAlpha = 1;
    text(pen, name, x + 22, y, { size: 13, colour: pen.colours.soft });
    x += 22 + pen.context.measureText(name).width + 22;
  }
}

const centre = (index: number, count: number) => PLOT.left + ((index + 0.5) * (PLOT.right - PLOT.left)) / count;

function drawPrices(pen: Pen, { hours }: Day) {
  const { context, colours } = pen;
  const settled = hours[0].actual !== null;
  const values = hours.flatMap((hour) => [hour.q10, hour.q90, 0, ...(settled ? [hour.actual!] : [])]);
  const marks = axisTicks(Math.min(...values), Math.max(...values), 5);
  const [low, high] = [marks[0], marks[marks.length - 1]];
  const y = (value: number) => PRICE.bottom - ((value - low) / (high - low)) * (PRICE.bottom - PRICE.top);
  for (const mark of marks) {
    gridline(pen, y(mark), mark === 0);
    text(pen, number(mark), PLOT.left - 12, y(mark) + 4, { size: 13, colour: colours.soft, align: "right" });
  }
  const series = (key: "q10" | "q25" | "q50" | "q75" | "q90" | "actual") =>
    hours.map((hour, index): [number, number] => [centre(index, hours.length), y(hour[key]!)]);
  for (const [lower, upper] of [["q10", "q90"], ["q25", "q75"]] as const) {
    path(context, [...series(upper), ...series(lower).reverse()]);
    context.globalAlpha = 0.2;
    context.fillStyle = colours.forecast;
    context.fill();
    context.globalAlpha = 1;
  }
  line(pen, series("q50"), colours.forecast);
  if (settled) line(pen, series("actual"), colours.ink);
  legend(
    pen,
    [
      ["P10–P90", colours.forecast, "wash"],
      ["P50, EUR/MWh", colours.forecast, "line"],
      ...(settled ? ([["Auction price", colours.ink, "line"]] as [string, string, "line"][]) : []),
    ],
    154,
  );
}

function drawSchedule(pen: Pen, { hours, plans, battery }: Day, choice: "cvar" | "lp") {
  const { context, colours } = pen;
  const plan = plans[choice];
  const middle = (POWER.top + POWER.bottom) / 2;
  const half = (POWER.bottom - POWER.top) / 2;
  for (const share of [-1, 0, 1]) {
    gridline(pen, middle - share * half, share === 0);
    text(pen, number(share * battery.power_mw), PLOT.left - 12, middle - share * half + 4, { size: 13, colour: colours.soft, align: "right" });
    text(pen, `${50 + 50 * share}%`, PLOT.right + 10, middle - share * half + 4, { size: 13, colour: colours.soft });
  }
  const width = Math.min(20, ((PLOT.right - PLOT.left) / hours.length) * 0.7);
  hours.forEach((_, index) => {
    const x = centre(index, hours.length) - width / 2;
    const up = (plan.discharge[index] / battery.power_mw) * half;
    const down = (plan.charge[index] / battery.power_mw) * half;
    for (const [height, top, colour, radii] of [
      [up, middle - up, colours.discharge, [4, 4, 0, 0]],
      [down, middle, colours.charge, [0, 0, 4, 4]],
    ] as const) {
      if (height < 0.5) continue;
      context.fillStyle = colour;
      context.beginPath();
      context.roundRect(x, top, width, height, [...radii]);
      context.fill();
    }
  });
  const soc = plan.soc_pct.slice(1);
  line(pen, soc.map((value, index) => [centre(index, hours.length), POWER.bottom - (value / 100) * 2 * half]), colours.ink);
  hours.forEach((hour, index) => {
    if (index % 3 === 0) text(pen, hour.label, centre(index, hours.length), POWER.bottom + 22, { size: 13, colour: colours.soft, align: "center" });
  });
  legend(
    pen,
    [
      ["Discharge, MW", colours.discharge, "box"],
      ["Charge, MW", colours.charge, "box"],
      ["State of charge", colours.ink, "line"],
    ],
    444,
  );
}

function drawSide(pen: Pen, day: Day, choice: "cvar" | "lp") {
  const { hours, metrics, battery } = day;
  const plan = day.plans[choice];
  const riskiest = hours.reduce((best, hour) => (hour.p_negative > best.p_negative ? hour : best));
  const mean = hours.reduce((sum, hour) => sum + hour.q50, 0) / hours.length;
  const rows: [string, string, string][] = [
    ["Average price (P50)", euro(mean, 1), "per MWh"],
    ["Chance of a negative price", percent(riskiest.p_negative), `highest hour, ${riskiest.label}`],
    ["Expected battery profit", euro(plan.expected_pnl), `${PLAN_NAMES[choice]}, ${number(battery.power_mw)} MW / ${number(battery.energy_mwh)} MWh`],
    plan.pnl !== null && metrics
      ? ["Realised battery profit", euro(plan.pnl), `${metrics.hours_covered}/${metrics.n_hours} hours inside the band`]
      : ["Worst 10% of scenarios", euro(plan.bad_case_pnl), "average profit"],
  ];
  pen.context.fillStyle = pen.colours.card;
  pen.context.beginPath();
  pen.context.roundRect(SIDE.left, 138, SIDE.right - SIDE.left, 474, 14);
  pen.context.fill();
  rows.forEach(([label, value, note], index) => {
    const y = 176 + index * 114;
    text(pen, label, SIDE.left + 22, y, { size: 14, colour: pen.colours.soft });
    text(pen, value, SIDE.left + 22, y + 42, { size: 44, figure: true });
    text(pen, note, SIDE.left + 22, y + 64, { size: 13, colour: pen.colours.soft });
  });
}
