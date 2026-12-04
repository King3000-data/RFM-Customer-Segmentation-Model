"""Charts saved to figures/ for the README and report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .rfm import KSearch

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"
LIGHT = "#b6d5f8"
NEUTRAL = "#a3a3a3"

# Color follows the segment, never its rank. Lapsed is neutral gray: it is the group to spend least on.
SEGMENT_COLORS = {
    "Champions": BLUE,
    "Needs attention": "#f47230",
    "New / promising": "#00b894",
    "Lapsed": NEUTRAL,
    "Loyal": "#6a4ce2",
    "Occasional": "#ee7fac",
    "At risk": "#ec4647",
    "Dormant": "#5f5f5f",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "text.color": TEXT,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)


def _order(rfm: pd.DataFrame) -> list[str]:
    return rfm.groupby("Segment")["MonetaryValue"].mean().sort_values(ascending=False).index.tolist()


def _colors(names) -> list[str]:
    return [SEGMENT_COLORS.get(n, NEUTRAL) for n in names]


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _save(fig, out: Path, name: str, note: str | None = None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    if note:
        fig.text(0.01, 0.01, note, fontsize=9.5, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05 if note else 0, 1, 1))
    path = out / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def k_selection(search: KSearch, out: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    panels = [
        (search.inertia, "Elbow: within-cluster sum of squares", "lower is tighter"),
        (search.silhouette, "Silhouette score", "higher is better"),
        (search.davies_bouldin, "Davies-Bouldin index", "lower is better"),
    ]
    for ax, (vals, title, hint) in zip(axes, panels):
        ax.axvline(search.best_k, color=MUTED, ls="--", lw=1)
        ax.plot(search.ks, vals, "-o", color=BLUE, lw=2, ms=7)
        i = search.ks.index(search.best_k)
        ax.plot(search.best_k, vals[i], "o", color=BLUE, ms=12, mfc="white", mew=2)
        ax.set_title(title)
        ax.set_xlabel(f"k (clusters) · {hint}")
        ax.set_xticks(search.ks)
        _grid(ax)
    axes[1].annotate(
        f"chosen k = {search.best_k}",
        (search.best_k, max(search.silhouette)),
        xytext=(8, 0),
        textcoords="offset points",
        color=TEXT,
        fontsize=11,
    )
    return _save(
        fig,
        out,
        "k-selection.png",
        "k = 2 scores highest but only splits active from lapsed customers. k = 3 and 4 tie on silhouette "
        "(within 0.005); k = 4 wins on Davies-Bouldin.",
    )


def segment_profiles(rfm: pd.DataFrame, out: Path) -> Path:
    order = _order(rfm)
    med = rfm.groupby("Segment")[["Recency", "Frequency", "MonetaryValue"]].median().reindex(order)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    spec = [
        ("Recency", "Days since last order", "{:,.0f}"),
        ("Frequency", "Orders", "{:,.0f}"),
        ("MonetaryValue", "Net spend (£)", "£{:,.0f}"),
    ]
    y = np.arange(len(order))
    for ax, (col, title, fmt) in zip(axes, spec):
        bars = ax.barh(y, med[col], color=_colors(order), height=0.6)
        ax.bar_label(bars, labels=[fmt.format(v) for v in med[col]], padding=4, fontsize=11)
        ax.set_yticks(y, order if ax is axes[0] else [""] * len(order))
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlim(0, med[col].max() * 1.3)
        ax.tick_params(axis="y", length=0)
        _grid(ax, "x")
    return _save(fig, out, "segment-profiles.png", "Medians per segment (robust to a few very large customers).")


def segment_share(prof: pd.DataFrame, out: Path) -> Path:
    order = prof.index.tolist()
    y = np.arange(len(order))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11, 5.2))
    c = ax.barh(y - h / 2 - 0.01, prof["ShareOfCustomers"] * 100, height=h, color=LIGHT, label="Share of customers")
    r = ax.barh(y + h / 2 + 0.01, prof["ShareOfRevenue"] * 100, height=h, color=BLUE, label="Share of net revenue")
    for bars in (c, r):
        ax.bar_label(bars, fmt="%.0f%%", padding=4, fontsize=11)
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(prof["ShareOfCustomers"].max(), prof["ShareOfRevenue"].max()) * 100 * 1.15)
    ax.set_xlabel("%")
    ax.set_title("Who drives revenue")
    ax.legend(loc="lower right", frameon=False)
    _grid(ax, "x")
    return _save(fig, out, "segment-share.png")


def scatter(rfm: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    order = _order(rfm)
    sizes = 12 + 160 * np.sqrt(rfm["Frequency"] / rfm["Frequency"].max())
    for seg in reversed(order):
        m = rfm["Segment"] == seg
        ax.scatter(
            rfm.loc[m, "Recency"],
            rfm.loc[m, "MonetaryValue"],
            s=sizes[m],
            color=SEGMENT_COLORS.get(seg, NEUTRAL),
            alpha=0.55,
            edgecolor="white",
            linewidth=0.5,
            label=seg,
        )
    ax.set_yscale("log")
    ax.set_title("Each customer by recency and spend (dot size = orders)")
    ax.set_xlabel("Days since last order")
    ax.set_ylabel("Net spend (£, log scale)")
    handles, labels = ax.get_legend_handles_labels()
    leg = ax.legend(handles[::-1], labels[::-1], loc="lower left", frameon=False, markerscale=1)
    for hnd in leg.legend_handles:
        hnd.set_sizes([60])
        hnd.set_alpha(1)
    _grid(ax, "both")
    return _save(fig, out, "customer-map.png")


def holdout(val: pd.DataFrame, out: Path) -> Path:
    order = val.index.tolist()
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(11, 4.6))
    bars = ax.barh(y, val["RepeatRate"] * 100, color=_colors(order), height=0.6)
    ax.bar_label(
        bars,
        labels=[f"{r:.0%} bought again · avg £{s:,.0f}" for r, s in zip(val["RepeatRate"], val["AvgFutureSpend"])],
        padding=4,
        fontsize=11,
    )
    overall = val.attrs.get("overall_repeat_rate")
    if overall is not None:
        ax.axvline(overall * 100, color=MUTED, ls="--", lw=1)
        ax.text(overall * 100, -0.55, f" all customers {overall:.0%}", color=MUTED, fontsize=10, va="bottom")
    ax.set_yticks(y, order)
    ax.set_ylim(len(order) - 0.5, -0.9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 135)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("% of customers who ordered again in the next 90 days")
    ax.set_title("Out-of-time check: do the segments predict what customers do next?")
    _grid(ax, "x")
    cutoff = val.attrs.get("cutoff")
    note = (
        f"Segments built only from orders before {cutoff:%d %b %Y}; behaviour measured in the 90 days after."
        if cutoff is not None
        else None
    )
    return _save(fig, out, "holdout-validation.png", note)


def top_countries(buys: pd.DataFrame, out: Path) -> Path:
    rev = buys.groupby("Country")["TotalCost"].sum().sort_values(ascending=False).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.barh(rev.index, rev.values / 1000, color=BLUE, height=0.6)
    ax.bar_label(bars, fmt="£%.0fk", padding=4, fontsize=11)
    ax.set_xscale("log")
    ax.set_title("Top 10 countries by revenue (log scale)")
    ax.set_xlabel("Revenue (£ thousands)")
    ax.tick_params(axis="y", length=0)
    _grid(ax, "x")
    return _save(fig, out, "top-countries.png")


def monthly_revenue(lines: pd.DataFrame, out: Path) -> Path:
    m = lines.set_index("InvoiceDate")["TotalCost"].resample("MS").sum()
    last_day = lines["InvoiceDate"].max()
    full = m.iloc[:-1] if last_day.day < 28 else m
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(full.index, full.values / 1000, "-o", color=BLUE, lw=2, ms=6)
    ax.set_title("Monthly net revenue")
    ax.set_ylabel("£ thousands")
    _grid(ax)
    note = f"{last_day:%B %Y} is left out: the data ends on {last_day:%d %B}." if len(full) < len(m) else None
    return _save(fig, out, "monthly-revenue.png", note)
