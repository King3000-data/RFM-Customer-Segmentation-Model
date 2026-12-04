"""Export every number the portfolio's interactive RFM page shows, straight from the pipeline.

python -m rfm_segmentation.pipeline --export-json path/to/rfm.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .rfm import FEATURES, KSearch


def _hist(values: np.ndarray, bins: int = 30) -> dict:
    counts, edges = np.histogram(values, bins=bins)
    return {"counts": counts.tolist(), "edges": [round(float(e), 4) for e in edges]}


def _r(x, nd=2):
    return round(float(x), nd)


def build(
    *,
    summary: dict,
    table: pd.DataFrame,
    scaled: pd.DataFrame,
    centers_scaled: np.ndarray,
    search: KSearch,
    prof: pd.DataFrame,
    holdout: pd.DataFrame,
    ari: np.ndarray,
    monthly: pd.Series,
) -> dict:
    logged = np.log1p(table[FEATURES].clip(lower=0))
    mean = logged.mean()
    std = logged.std(ddof=0)  # StandardScaler uses the population standard deviation
    seg_order = prof.index.tolist()
    # Cluster id -> segment name, then centers in standardized space and back in original units.
    names = table.groupby("Cluster")["Segment"].first()
    centers = []
    for cid, row in enumerate(centers_scaled):
        orig = np.expm1(row * std.to_numpy() + mean.to_numpy())
        centers.append(
            {
                "segment": names[cid],
                "scaled": [_r(v, 4) for v in row],
                "typical": {"recency": _r(orig[0], 1), "frequency": _r(orig[1], 2), "monetary": _r(orig[2], 2)},
            }
        )
    seg_index = {s: i for i, s in enumerate(seg_order)}
    customers = [
        [int(r), int(f), _r(m), seg_index[s]]
        for r, f, m, s in table[["Recency", "Frequency", "MonetaryValue", "Segment"]].itertuples(index=False)
    ]
    return {
        "source": "King3000-data/RFM-Customer-Segmentation-Model, python -m rfm_segmentation.pipeline",
        "summary": summary,
        "features": {
            col: {
                "raw": _hist(table[col].to_numpy()),
                "log": _hist(logged[col].to_numpy()),
                "skewRaw": _r(table[col].skew(), 2),
                "skewLog": _r(logged[col].skew(), 2),
                "median": _r(table[col].median(), 2),
                "mean": _r(table[col].mean(), 2),
            }
            for col in FEATURES
        },
        "scaler": {"mean": [_r(v, 6) for v in mean], "std": [_r(v, 6) for v in std]},
        "kSearch": {
            "k": search.ks,
            "inertia": [_r(v, 1) for v in search.inertia],
            "silhouette": [_r(v, 4) for v in search.silhouette],
            "daviesBouldin": [_r(v, 4) for v in search.davies_bouldin],
            "best": search.best_k,
        },
        "centers": centers,
        "segments": [
            {
                "name": s,
                "customers": int(p.Customers),
                "shareCustomers": _r(p.ShareOfCustomers, 4),
                "shareRevenue": _r(p.ShareOfRevenue, 4),
                "revenue": _r(p.TotalSpend),
                "medianRecency": _r(p.MedianRecencyDays, 1),
                "avgRecency": _r(p.AvgRecencyDays, 1),
                "medianOrders": _r(table.loc[table.Segment == s, "Frequency"].median(), 1),
                "avgOrders": _r(p.AvgOrders, 2),
                "medianSpend": _r(p.MedianSpend),
                "avgSpend": _r(p.AvgSpend),
                "action": p.Action,
            }
            for s, p in prof.iterrows()
        ],
        "customers": {"columns": ["recency", "frequency", "monetary", "segment"], "rows": customers},
        "holdout": {
            "cutoff": str(holdout.attrs["cutoff"].date()),
            "days": 90,
            "overallRepeatRate": _r(holdout.attrs["overall_repeat_rate"], 4),
            "segments": [
                {
                    "name": s,
                    "customers": int(h.Customers),
                    "repeatRate": _r(h.RepeatRate, 4),
                    "avgFutureSpend": _r(h.AvgFutureSpend),
                    "shareFutureRevenue": _r(h.ShareOfFutureRevenue, 4),
                }
                for s, h in holdout.iterrows()
            ],
        },
        "stability": {
            "ari": [_r(v, 4) for v in sorted(ari)],
            "median": _r(np.median(ari), 4),
            "p5": _r(np.percentile(ari, 5), 4),
        },
        "monthlyRevenue": [{"month": d.strftime("%Y-%m"), "revenue": _r(v)} for d, v in monthly.items()],
    }


def write(payload: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
    return path
