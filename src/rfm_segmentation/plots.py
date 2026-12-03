"""Charts saved to figures/ for the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .rfm import FEATURES, KSearch

sns.set_theme(style="whitegrid", context="talk")
PALETTE = "viridis"
SEGMENT_COLORS = {
    "Champions": "#1f618d",
    "Loyal": "#28b463",
    "Promising": "#76d7c4",
    "Needs attention": "#f5b041",
    "Occasional": "#af7ac5",
    "Cooling off": "#e59866",
    "Dormant": "#aab7b8",
    "At risk / lapsed": "#cb4335",
}


def _segment_order(rfm: pd.DataFrame) -> list[str]:
    return rfm.groupby("Segment")["MonetaryValue"].mean().sort_values(ascending=False).index.tolist()


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def k_selection(search: KSearch, out: Path) -> Path:
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    a.plot(search.ks, search.inertia, "o-")
    a.set(title="Elbow method", xlabel="k (clusters)", ylabel="Within-cluster sum of squares")
    b.plot(search.ks, search.silhouette, "o-", color="tab:green")
    b.axvline(search.best_k, ls="--", color="tab:red")
    b.set(title=f"Silhouette score (best k = {search.best_k})", xlabel="k (clusters)", ylabel="Silhouette")
    for ax in (a, b):
        ax.axvline(search.best_k, ls="--", color="tab:red", alpha=0.6)
    return _save(fig, out, "k-selection.png")


def segment_profiles(rfm: pd.DataFrame, out: Path) -> Path:
    order = _segment_order(rfm)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    titles = {"Recency": "Days since last order", "Frequency": "Orders", "MonetaryValue": "Total spend (£)"}
    for ax, col in zip(axes, FEATURES):
        sns.barplot(
            data=rfm,
            x="Segment",
            y=col,
            order=order,
            ax=ax,
            palette=SEGMENT_COLORS,
            hue="Segment",
            legend=False,
            errorbar=None,
        )
        ax.set(title=titles[col], xlabel="", ylabel="")
        ax.tick_params(axis="x", rotation=30)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
    return _save(fig, out, "segment-profiles.png")


def segment_share(prof: pd.DataFrame, out: Path) -> Path:
    data = prof[["ShareOfCustomers", "ShareOfRevenue"]].rename(
        columns={"ShareOfCustomers": "Share of customers", "ShareOfRevenue": "Share of revenue"}
    )
    fig, ax = plt.subplots(figsize=(11, 5.5))
    (data * 100).plot(kind="barh", ax=ax, color=["#7fb3d5", "#1f618d"])
    ax.invert_yaxis()
    ax.set(xlabel="%", ylabel="", title="Who drives revenue")
    ax.set_xlim(0, (data.values.max() * 100) * 1.15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.0f%%", padding=3, fontsize=12)
    return _save(fig, out, "segment-share.png")


def scatter(rfm: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(
        data=rfm,
        x="Recency",
        y="MonetaryValue",
        hue="Segment",
        hue_order=_segment_order(rfm),
        size="Frequency",
        sizes=(10, 300),
        alpha=0.6,
        palette=SEGMENT_COLORS,
        ax=ax,
    )
    ax.set_yscale("log")
    ax.set(
        title="Customers by recency and spend (size = orders)",
        xlabel="Days since last order",
        ylabel="Total spend (£, log)",
    )
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=11)
    return _save(fig, out, "customer-map.png")


def top_countries(sales: pd.DataFrame, out: Path) -> Path:
    rev = sales.groupby("Country")["TotalCost"].sum().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(x=rev.values / 1000, y=rev.index, ax=ax, palette=PALETTE, hue=rev.index, legend=False)
    ax.set(title="Top 10 countries by revenue", xlabel="Revenue (£ thousands)", ylabel="")
    return _save(fig, out, "top-countries.png")


def monthly_revenue(sales: pd.DataFrame, out: Path) -> Path:
    m = sales.set_index("InvoiceDate")["TotalCost"].resample("MS").sum()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(m.index, m.values / 1000, "o-")
    ax.set(title="Monthly revenue", xlabel="", ylabel="£ thousands")
    return _save(fig, out, "monthly-revenue.png")
