"""Build the RFM table and cluster customers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["Recency", "Frequency", "MonetaryValue"]


def build_rfm(lines: pd.DataFrame, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per customer.

    Recency: days since the last purchase, relative to the day after the last invoice.
    Frequency: number of distinct purchase invoices (orders), not invoice lines.
    MonetaryValue: total spend net of returns.

    `lines` may include returns (IsReturn=True, negative quantity); they reduce spend but
    don't count as orders. Customers whose net spend is zero or less are dropped.
    """
    if "IsReturn" not in lines:
        lines = lines.assign(IsReturn=lines["Quantity"] < 0)
    buys = lines[~lines["IsReturn"]]
    if snapshot is None:
        snapshot = buys["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = buys.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda s: (snapshot - s.max()).days),
        Frequency=("InvoiceNo", "nunique"),
    )
    net = lines.groupby("CustomerID")["TotalCost"].sum()
    rfm["MonetaryValue"] = net.reindex(rfm.index).round(2)  # rounding removes float residue like 1e-14
    return rfm[rfm["MonetaryValue"] > 0]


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
    davies_bouldin: list[float]
    best_k: int


def choose_k(scaled: pd.DataFrame, k_range=range(2, 9), min_k: int = 3, tol: float = 0.005, seed: int = 42) -> KSearch:
    """Score each k with inertia (elbow), silhouette (higher is better) and Davies-Bouldin (lower is better).

    The pick is the k >= `min_k` with the best silhouette. When several are within `tol` of that
    silhouette (a statistical tie), the one with the lowest Davies-Bouldin index wins.
    k = 2 is scored and shown, but it only separates "active" from "lapsed", which is too coarse to act on.
    """
    ks, inertia, sil, dbi = [], [], [], []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(scaled)
        ks.append(k)
        inertia.append(float(km.inertia_))
        sil.append(float(silhouette_score(scaled, km.labels_)))
        dbi.append(float(davies_bouldin_score(scaled, km.labels_)))
    eligible = [i for i, k in enumerate(ks) if k >= min_k] or list(range(len(ks)))
    top = max(sil[i] for i in eligible)
    tied = [i for i in eligible if sil[i] >= top - tol]
    best = min(tied, key=lambda i: dbi[i])
    return KSearch(ks, inertia, sil, dbi, ks[best])


def fit(scaled: pd.DataFrame, k: int, seed: int = 42) -> KMeans:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(scaled)


def cluster(scaled: pd.DataFrame, k: int, seed: int = 42) -> np.ndarray:
    return fit(scaled, k, seed).labels_


# Names by quadrant of (recent?, valuable?), with a second name if two clusters share a quadrant.
QUADRANT_NAMES = {
    (True, True): ["Champions", "Loyal"],
    (True, False): ["New / promising", "Occasional"],
    (False, True): ["Needs attention", "At risk"],
    (False, False): ["Lapsed", "Dormant"],
}


def name_clusters(scaled: pd.DataFrame, labels) -> dict:
    """Map each cluster id to a business name from its centroid in standardized RFM space.

    recent   = centroid recency below the average customer's (fewer days since last order)
    valuable = average of the frequency and spend centroids above the average customer's
    Within a quadrant, the more valuable cluster gets the first name.
    """
    cent = scaled.groupby(np.asarray(labels)).mean()
    recent = cent["Recency"] < 0
    value = (cent["Frequency"] + cent["MonetaryValue"]) / 2
    names = {}
    for quad, options in QUADRANT_NAMES.items():
        members = [c for c in cent.index if (bool(recent[c]), bool(value[c] > 0)) == quad]
        for i, c in enumerate(sorted(members, key=lambda c: -value[c])):
            names[c] = options[i] if i < len(options) else f"{options[-1]} {i}"
    return names


def name_segments(rfm: pd.DataFrame, scaled: pd.DataFrame) -> pd.Series:
    names = name_clusters(scaled, rfm["Cluster"])
    return rfm["Cluster"].map(names)


ACTIONS = {
    "Champions": "Reward: VIP perks, early access, referral asks.",
    "Loyal": "Retain: loyalty points, bundles, personal thank-yous.",
    "New / promising": "Convert: a second-order incentive and onboarding emails.",
    "Occasional": "Nurture: seasonal campaigns.",
    "Needs attention": "Re-engage now: personal outreach and a targeted offer before they lapse.",
    "At risk": "Win back: strong offer while they still remember the brand.",
    "Lapsed": "One low-cost win-back offer, then suppress if no response.",
    "Dormant": "Suppress from paid campaigns.",
}


def profile(rfm: pd.DataFrame) -> pd.DataFrame:
    prof = (
        rfm.groupby("Segment")
        .agg(
            Customers=("Recency", "size"),
            AvgRecencyDays=("Recency", "mean"),
            MedianRecencyDays=("Recency", "median"),
            AvgOrders=("Frequency", "mean"),
            AvgSpend=("MonetaryValue", "mean"),
            MedianSpend=("MonetaryValue", "median"),
            TotalSpend=("MonetaryValue", "sum"),
        )
        .sort_values("AvgSpend", ascending=False)
    )
    prof["ShareOfCustomers"] = prof["Customers"] / prof["Customers"].sum()
    prof["ShareOfRevenue"] = prof["TotalSpend"] / prof["TotalSpend"].sum()
    prof["Action"] = prof.index.map(ACTIONS)
    return prof


def stability(scaled: pd.DataFrame, k: int, n_boot: int = 30, seed: int = 42) -> np.ndarray:
    """Adjusted Rand index between the full-data clustering and clusterings fit on bootstrap resamples."""
    base = fit(scaled, k, seed)
    rng = np.random.default_rng(seed)
    scores = []
    for b in range(n_boot):
        idx = rng.choice(len(scaled), len(scaled), replace=True)
        km = KMeans(n_clusters=k, n_init=10, random_state=b).fit(scaled.iloc[idx])
        scores.append(adjusted_rand_score(base.labels_, km.predict(scaled)))
    return np.array(scores)


def holdout_validation(lines: pd.DataFrame, k: int, holdout_days: int = 90, seed: int = 42) -> pd.DataFrame:
    """Segment customers on data before a cutoff, then measure what each segment did afterwards.

    The last `holdout_days` of data are hidden. Customers are segmented on everything before the
    cutoff, exactly as in the main pipeline, and each segment's repeat-purchase rate and spend in the
    hidden window are reported. If the segments mean something, Champions should buy again far more
    often than Lapsed customers.
    """
    cutoff = lines["InvoiceDate"].max().normalize() + pd.Timedelta(days=1) - pd.Timedelta(days=holdout_days)
    past = lines[lines["InvoiceDate"] < cutoff]
    future = lines[lines["InvoiceDate"] >= cutoff]

    table = build_rfm(past, snapshot=cutoff)
    scaled = scale(table)
    table["Cluster"] = cluster(scaled, k, seed)
    table["Segment"] = name_segments(table, scaled)

    fut_buys = future[~future["IsReturn"]] if "IsReturn" in future else future[future["Quantity"] > 0]
    fut_orders = fut_buys.groupby("CustomerID")["InvoiceNo"].nunique()
    fut_spend = future.groupby("CustomerID")["TotalCost"].sum()
    table["Purchased"] = table.index.isin(fut_orders.index)
    table["FutureSpend"] = fut_spend.reindex(table.index).fillna(0).clip(lower=0)

    out = table.groupby("Segment").agg(
        Customers=("Purchased", "size"),
        RepeatRate=("Purchased", "mean"),
        AvgFutureSpend=("FutureSpend", "mean"),
        FutureRevenue=("FutureSpend", "sum"),
    )
    out["ShareOfFutureRevenue"] = out["FutureRevenue"] / out["FutureRevenue"].sum()
    out.attrs["cutoff"] = cutoff
    out.attrs["overall_repeat_rate"] = table["Purchased"].mean()
    return out.sort_values("RepeatRate", ascending=False)
