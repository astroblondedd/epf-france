import { lazy, Suspense, useEffect, useState } from "react";
import { GateClock } from "./components/GateClock";
import { Desk } from "./pages/Desk";

const Replay = lazy(() => import("./pages/Replay"));
const TrackRecord = lazy(() => import("./pages/TrackRecord"));
const Methodology = lazy(() => import("./pages/Methodology"));

const PAGES = [
  { path: "", name: "Day-Ahead Desk", Page: Desk },
  { path: "replay", name: "Replay & Stress Days", Page: Replay },
  { path: "track-record", name: "Track Record", Page: TrackRecord },
  { path: "methodology", name: "Methodology & Audit", Page: Methodology },
];

export function App() {
  const hash = useHash();
  const current = PAGES.find((page) => page.path === hash.split("/")[0]) ?? PAGES[0];

  useEffect(() => {
    document.title = `${current.name} · French power`;
    window.scrollTo(0, 0);
  }, [current]);

  return (
    <div className="mx-auto max-w-7xl px-4 pb-12 sm:px-6">
      <header className="mb-6 flex flex-wrap items-end justify-between gap-x-6 border-b border-line">
        <nav aria-label="Pages" className="-mb-px flex max-w-full gap-6 overflow-x-auto sm:gap-8">
          {PAGES.map((page) => (
            <a
              key={page.name}
              href={`#${page.path}`}
              aria-current={page === current ? "page" : undefined}
              className={`whitespace-nowrap border-b-2 pb-3 pt-4 font-figure text-xl font-semibold transition-colors sm:text-2xl ${
                page === current ? "border-ink text-ink" : "border-transparent text-soft hover:text-ink"
              }`}
            >
              {page.name}
            </a>
          ))}
        </nav>
        <GateClock />
      </header>
      <main>
        <Suspense fallback={null}>
          <current.Page />
        </Suspense>
      </main>
    </div>
  );
}

export function useHash(): string {
  const [hash, setHash] = useState(window.location.hash.slice(1));
  useEffect(() => {
    const update = () => setHash(window.location.hash.slice(1));
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return hash;
}
