import { euro, PLAN_NAMES, PLANS, signedEuro } from "../format";
import type { Plans, WhatIfResult } from "../types";

/** Strategies side by side. With a baseline, the change against the default battery is added. */
export function PlanTable({ plans, baseline }: { plans: Plans; baseline?: WhatIfResult["baseline"] }) {
  const settled = plans.cvar.pnl !== null;
  const change = (name: (typeof PLANS)[number]) => {
    const before = baseline?.[name];
    const now = plans[name];
    if (!before || !now) return null;
    return settled ? now.pnl! - before.pnl! : now.expected_pnl - before.expected_pnl;
  };
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm tabular-nums">
        <thead className="text-xs text-soft">
          <tr className="[&>th]:pb-2 [&>th]:font-normal">
            <th className="text-left">Strategy</th>
            <th className="pl-3 text-right">Expected</th>
            <th className="pl-3 text-right">Worst 10%</th>
            {settled && <th className="pl-3 text-right">Realised</th>}
            {baseline && <th className="pl-3 text-right">Change</th>}
          </tr>
        </thead>
        <tbody>
          {PLANS.map((name) => {
            const plan = plans[name];
            if (!plan) return null;
            const oracle = name === "oracle";
            const delta = change(name);
            return (
              <tr key={name} className="border-t border-line [&>td]:py-2.5">
                <td>
                  <span className="flex items-center gap-2">
                    <span aria-hidden className="size-2.5 rounded-[3px]" style={{ background: `var(--color-${name})` }} />
                    {PLAN_NAMES[name]}
                  </span>
                </td>
                <td className="pl-3 text-right text-soft">{oracle ? "–" : euro(plan.expected_pnl)}</td>
                <td className="pl-3 text-right text-soft">{oracle ? "–" : euro(plan.bad_case_pnl)}</td>
                {settled && <td className="pl-3 text-right font-semibold">{euro(plan.pnl!)}</td>}
                {baseline && <td className="pl-3 text-right">{delta === null ? "–" : signedEuro(delta)}</td>}
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="mt-3 text-xs leading-relaxed text-soft">
        Expected and Worst 10% come from the 50 price scenarios known before the auction.
        {settled && " Realised uses the auction prices, after losses and wear."}
        {baseline && settled && " Change compares realised profit with the default battery."}
      </p>
    </div>
  );
}
