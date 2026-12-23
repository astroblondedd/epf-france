import { useEffect, useState } from "react";
import type { BatteryParams, WhatIfResult } from "./types";

async function getJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response.json();
}

/** Load ``url``, keeping the previous answer on screen while the next one is on its way. */
export function useJson<T>(url: string | null, refreshMs = 0) {
  const [state, setState] = useState<{ url: string | null; data: T | null; failed: boolean }>({
    url: null,
    data: null,
    failed: false,
  });

  useEffect(() => {
    if (!url) return;
    const controller = new AbortController();
    const load = () =>
      getJson<T>(url, { signal: controller.signal }).then(
        (data) => setState({ url, data, failed: false }),
        () => {
          if (!controller.signal.aborted) setState((previous) => ({ ...previous, url, failed: true }));
        },
      );
    load();
    const timer = refreshMs ? setInterval(load, refreshMs) : undefined;
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, [url, refreshMs]);

  return { data: state.data, failed: state.failed && state.url === url, loading: state.url !== url };
}

/** Re-solve the day whenever a slider settles for a moment. */
export function useWhatIf(date: string | null, battery: BatteryParams | null) {
  const [state, setState] = useState<{ result: WhatIfResult | null; failed: boolean; busy: boolean }>({
    result: null,
    failed: false,
    busy: false,
  });

  useEffect(() => {
    if (!date || !battery) return;
    const controller = new AbortController();
    setState((previous) => ({ ...previous, busy: true }));
    const timer = setTimeout(() => {
      getJson<WhatIfResult>("/api/dispatch/what-if", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...battery, delivery_date: date }),
        signal: controller.signal,
      }).then(
        (result) => setState({ result, failed: false, busy: false }),
        () => {
          if (!controller.signal.aborted) setState((previous) => ({ ...previous, failed: true, busy: false }));
        },
      );
    }, 120);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [date, battery]);

  return state;
}
