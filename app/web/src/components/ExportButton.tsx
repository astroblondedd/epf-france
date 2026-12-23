import { Download } from "lucide-react";
import { useState } from "react";
import { renderDeskCard } from "../deskCard";
import type { Day } from "../types";

export function ExportButton({ day, choice }: { day: Day; choice: "cvar" | "lp" }) {
  const [failed, setFailed] = useState(false);

  const save = async () => {
    try {
      const url = URL.createObjectURL(await renderDeskCard(day, choice));
      const name = `french-day-ahead-${day.delivery_date}-${choice}.png`;
      Object.assign(document.createElement("a"), { href: url, download: name }).click();
      setTimeout(() => URL.revokeObjectURL(url), 10_000);
      setFailed(false);
    } catch {
      setFailed(true);
    }
  };

  return (
    <button
      type="button"
      onClick={save}
      className="flex items-center gap-2 rounded-lg border border-line bg-card px-4 py-2 text-sm font-semibold hover:border-soft/50 hover:bg-raised"
    >
      <Download size={16} aria-hidden />
      {failed ? "Export failed, try again" : "Export Desk Card (PNG)"}
    </button>
  );
}
