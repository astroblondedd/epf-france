import { useEffect, useState } from "react";
import { useJson } from "../api";
import { dayName } from "../format";
import type { Auction } from "../types";

/** Time left before the next auction closes, on the server's clock. */
export function GateClock() {
  const { data } = useJson<Auction>("/api/auction", 600_000);
  const [offset, setOffset] = useState(0);
  const [now, setNow] = useState(Date.now);

  useEffect(() => {
    if (data) setOffset(Date.parse(data.now) - Date.now());
  }, [data]);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);

  if (!data) return null;
  const seconds = Math.max(0, Math.floor((Date.parse(data.gate_closure) - now - offset) / 1000));
  const parts = [seconds / 3600, (seconds / 60) % 60, seconds % 60].map((part) => String(Math.floor(part)).padStart(2, "0"));
  return (
    <p className="py-3 text-xs text-soft">
      Auction for {dayName(data.next_delivery_date, "short")} closes in{" "}
      <span className="font-semibold tabular-nums text-ink">{parts.join(":")}</span>
    </p>
  );
}
