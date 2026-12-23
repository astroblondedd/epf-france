import { number, percent } from "../format";
import type { Hour, Plan } from "../types";

export function HourlyTable({ hours, plan }: { hours: Hour[]; plan: Plan }) {
  const head = ["Hour", "P10", "P25", "P50", "P75", "P90", "Actual", "Below zero", "Charge MW", "Discharge MW", "SoC"];
  return (
    <details className="group rounded-xl bg-card px-5 py-4">
      <summary className="text-[15px] font-semibold marker:text-soft">Hourly values</summary>
      <div className="mt-4 overflow-x-auto">
        <table className="w-full min-w-176 text-sm tabular-nums">
          <thead className="text-xs text-soft">
            <tr>
              {head.map((name, index) => (
                <th key={name} className={`pb-2 font-normal ${index ? "text-right" : "text-left"}`}>
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {hours.map((hour, index) => (
              <tr key={hour.utc} className="border-t border-line [&>td]:py-1.5 [&>td]:text-right">
                <td className="!text-left">{hour.label}</td>
                {[hour.q10, hour.q25, hour.q50, hour.q75, hour.q90].map((value, k) => (
                  <td key={k} className={k === 2 ? "font-semibold" : "text-soft"}>
                    {number(value, 1)}
                  </td>
                ))}
                <td>{hour.actual === null ? "–" : number(hour.actual, 1)}</td>
                <td>{percent(hour.p_negative)}</td>
                <td>{number(plan.charge[index], 1)}</td>
                <td>{number(plan.discharge[index], 1)}</td>
                <td>{number(plan.soc_pct[index + 1])}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
