"""Build the RFM table and cluster customers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["Recency", "Frequency", "MonetaryValue"]


def build_rfm(sales: pd.DataFrame, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per customer.

    Recency: days since last purchase, relative to the day after the last invoice.
    Frequency: number of distinct invoices (orders), not invoice lines.
    MonetaryValue: total spend.
    """
    if snapshot is None:
        snapshot = sales["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = sales.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda s: (snapshot - s.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        MonetaryValue=("TotalCost", "sum"),
    )
    return rfm


def scale(rfm: pd.DataFrame) -> pd.DataFrame:
    """Log-transform (all three are right-skewed) then standardize."""
    logged = np.log1p(rfm[FEATURES].clip(lower=0))
    scaled = StandardScaler().fit_transform(logged)
    return pd.DataFrame(scaled, columns=FEATURES, index=rfm.index)


@dataclass
class KSearch:
    ks: list[int]
    inertia: list[float]
    silhouette: list[float]
    best_k: int


def choose_k(scaled: pd.DataFrame, k_range=range(3, 9), seed: int = 42) -> KSearch:
    """Score each k with inertia (elbow) and silhouette; pick the k with the best silhouette.

    The search starts at 3: k = 2 always scores well but only splits "active" from "lapsed",
    which is too coarse to act on. Pass a different range to override.
    """
    ks, inertia, sil = [], [], []
    sample = min(len(scaled), 5000)
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(scaled)
        ks.append(k)
        inertia.append(float(km.inertia_))
        sil.append(float(silhouette_score(scaled, km.labels_, sample_size=sample, random_state=seed)))
    best_k = ks[int(np.argmax(sil))]
    return KSearch(ks, inertia, sil, best_k)


def cluster(scaled: pd.DataFrame, k: int, seed: int = 42) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(scaled)


def name_segments(rfm: pd.DataFrame) -> pd.Series:
    """Give each cluster a business name by ranking its mean R, F and M.

    Each cluster gets a score: lower recency is better, higher frequency and spend are better.
    The best-scoring cluster is "Champions", the worst is "At risk / lapsed",
    and anything in between is "Loyal" / "Promising" / "Needs attention".
    """
    prof = rfm.groupby("Cluster")[FEATURES].mean()
    score = -prof["Recency"].rank() + prof["Frequency"].rank() + prof["MonetaryValue"].rank()
    order = score.sort_values(ascending=False).index.tolist()
    middle = ["Loyal", "Promising", "Needs attention", "Occasional", "Cooling off", "Dormant"]
    names = {}
    for i, c in enumerate(order):
        if i == 0:
            names[c] = "Champions"
        elif i == len(order) - 1:
            names[c] = "At risk / lapsed"
        else:
            names[c] = middle[i - 1]
    return rfm["Cluster"].map(names)


ACTIONS = {
    "Champions": "Reward: VIP perks, early access, referral asks.",
    "Loyal": "Retain: loyalty points, bundles, personal thank-yous.",
    "Promising": "Grow: cross-sell and second-purchase incentives.",
    "Needs attention": "Re-engage: time-limited offers and reminders.",
    "Occasional": "Nurture: seasonal campaigns.",
    "Cooling off": "Win back before they lapse.",
    "Dormant": "Low-cost win-back only.",
    "At risk / lapsed": "Win back: strong one-time offer, then suppress if no response.",
}


def profile(rfm: pd.DataFrame) -> pd.DataFrame:
    prof = (
        rfm.groupby("Segment")
        .agg(
            Customers=("Recency", "size"),
            AvgRecencyDays=("Recency", "mean"),
            AvgOrders=("Frequency", "mean"),
            AvgSpend=("MonetaryValue", "mean"),
            TotalSpend=("MonetaryValue", "sum"),
        )
        .sort_values("AvgSpend", ascending=False)
    )
    prof["ShareOfCustomers"] = prof["Customers"] / prof["Customers"].sum()
    prof["ShareOfRevenue"] = prof["TotalSpend"] / prof["TotalSpend"].sum()
    prof["Action"] = prof.index.map(ACTIONS)
    return prof
