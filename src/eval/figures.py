"""Dark-mode matplotlib figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, QCOLS, QUANTILES, TZ
from src.eval.metrics import pinball

SURFACE, INK, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
# Fixed colour per entity, in the validated categorical order for dark surfaces.
MODEL_STYLE = {"naive": ("Seasonal naive", "#338ced"), "lear": ("LEAR", "#e76624"),
               "lgbm": ("LightGBM", "#00a888"), "lgbm_cqr": ("LightGBM + conformal", "#d28e05")}
STRATEGY_STYLE = {"oracle": ("Perfect foresight", "#338ced"), "naive_tou": ("Fixed time of use", "#e76624"),
                  "deterministic_lp": ("LP on median forecast", "#00a888"),
                  "stochastic_cvar": ("Stochastic CVaR", "#d28e05")}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "grid.color": GRID, "grid.linewidth": 0.7, "axes.grid": True,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "figure.dpi": 150,
})


def _save(fig: plt.Figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def dramatic_week(fc: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The 7-day window with the largest spike among those with at least five negative hours."""
    g = fc.groupby("delivery_date")["y"]
    d = pd.DataFrame({"min": g.min(), "max": g.max(), "neg": g.agg(lambda s: int((s < 0).sum()))})
    r = pd.DataFrame({"neg": d["neg"].rolling(7).sum(), "range": d["max"].rolling(7).max() - d["min"].rolling(7).min()})
    cand = r[r["neg"] >= 5] if (r["neg"] >= 5).any() else r
    end = cand["range"].idxmax()
    return end - pd.Timedelta(days=6), end


def fan_chart(fc: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    a, b = dramatic_week(fc)
    w = fc[(fc["delivery_date"] >= a) & (fc["delivery_date"] <= b)]
    t = w.index.tz_convert(TZ).tz_localize(None)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.fill_between(t, w["q10"], w["q90"], color="#1757ac", alpha=0.55, lw=0, label="80% interval (q10 to q90)")
    ax.fill_between(t, w["q25"], w["q75"], color="#338ced", alpha=0.60, lw=0, label="50% interval (q25 to q75)")
    ax.plot(t, w["q50"], color="#cce3fd", lw=1.6, label="Median forecast")
    ax.plot(t, w["y"], color="#e76624", lw=2, label="Actual price")
    ax.axhline(0, color=MUTED, lw=1)
    cov = ((w["y"] >= w["q10"]) & (w["y"] <= w["q90"])).mean()
    ax.set_title(f"French day-ahead price, {a:%d %b} to {b:%d %b %Y}: "
                 f"{cov:.0%} of hours fell inside the 80% interval", pad=30)
    ax.set_ylabel("EUR/MWh")
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.set_xlim(t[0], t[-1])
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    _save(fig, "fan_chart.png")
    return a, b


def calibration(fcs: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for m, df in fcs.items():
        label, color = MODEL_STYLE[m]
        d = df.dropna(subset=["y", *QCOLS])
        y, q, h = d["y"].to_numpy(), d[list(QCOLS)].to_numpy(), d["hour_local"]
        axes[0].plot(QUANTILES, [(y <= q[:, j]).mean() for j in range(5)], "-o", color=color, lw=2, ms=6, label=label)
        inside = pd.Series((y >= q[:, 0]) & (y <= q[:, 4]), index=d.index)
        axes[1].plot(100 * inside.groupby(h.to_numpy()).mean(), color=color, lw=2)
        axes[2].plot(pd.Series(pinball(y, q).mean(axis=1), index=d.index).groupby(h.to_numpy()).mean(), color=color, lw=2)
    axes[0].plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    axes[0].set(title="Reliability (dashed = perfect)", xlabel="Nominal quantile", ylabel="Share of prices below",
                xlim=(0, 1), ylim=(0, 1))
    axes[1].axhline(80, color=MUTED, lw=1, ls="--")
    axes[1].set(title="Coverage of the 80% interval by hour", xlabel="Local hour", ylabel="%")
    axes[2].set(title="Mean pinball loss by hour", xlabel="Local hour", ylabel="EUR/MWh", ylim=(0, None))
    for ax in axes[1:]:
        ax.set_xticks(range(0, 24, 4))
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    _save(fig, "calibration.png")


def cumulative_pnl(daily: pd.DataFrame, power_mw: float) -> None:
    pnl = daily.pivot(index="delivery_date", columns="strategy", values="pnl_eur").dropna().cumsum() / 1e6
    fig, ax = plt.subplots(figsize=(11, 5))
    ends = []
    for s, (label, color) in STRATEGY_STYLE.items():
        ax.plot(pnl.index, pnl[s], color=color, lw=2, label=label)
        ends.append([pnl[s].iloc[-1], f"{label}: {pnl[s].iloc[-1]:.2f}"])
    # Direct labels, pushed apart so that close curves stay readable.
    ends.sort()
    gap = 0.05 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    pos = [e[0] for e in ends]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    for y, (_, text) in zip(pos, ends):
        ax.annotate(text, (pnl.index[-1], y), xytext=(8, 0), textcoords="offset points", va="center", color=INK)
    ax.set_title(f"Cumulative realised PnL, {power_mw:.0f} MW / 2 h battery (million EUR, after losses and degradation)", pad=26)
    ax.set_ylabel("million EUR")
    ax.set_xlim(pnl.index[0], pnl.index[-1])
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    _save(fig, "cumulative_pnl.png")
