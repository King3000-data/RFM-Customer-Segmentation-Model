"""End-to-end pipeline: download -> clean -> RFM -> K-Means -> segments -> charts.

Run with:  python -m rfm_segmentation.pipeline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, export, plots
from . import rfm as rfm_mod

ROOT = Path(__file__).resolve().parents[2]


def run(
    raw_path: Path | None = None,
    out_dir: Path = ROOT / "output",
    fig_dir: Path = ROOT / "figures",
    k: int | None = None,
    seed: int = 42,
    export_json: Path | None = None,
) -> dict:
    raw_path = raw_path or data.download(ROOT / "data")
    raw = data.load_raw(raw_path)
    lines = data.clean(raw)
    buys = data.purchases(lines)

    table = rfm_mod.build_rfm(lines)
    scaled = rfm_mod.scale(table)
    search = rfm_mod.choose_k(scaled, seed=seed)
    chosen_k = k or search.best_k
    model = rfm_mod.fit(scaled, chosen_k, seed=seed)
    table["Cluster"] = model.labels_
    table["Segment"] = rfm_mod.name_segments(table, scaled)
    prof = rfm_mod.profile(table)
    ari = rfm_mod.stability(scaled, chosen_k, seed=seed)
    holdout = rfm_mod.holdout_validation(lines, chosen_k, seed=seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "customer_segments.csv")
    prof.to_csv(out_dir / "segment_profile.csv")
    holdout.to_csv(out_dir / "holdout_validation.csv")
    pd.DataFrame(
        {
            "k": search.ks,
            "inertia": search.inertia,
            "silhouette": search.silhouette,
            "davies_bouldin": search.davies_bouldin,
        }
    ).to_csv(out_dir / "k_search.csv", index=False)

    plots.k_selection(search, fig_dir)
    plots.segment_profiles(table, fig_dir)
    plots.segment_share(prof, fig_dir)
    plots.scatter(table, fig_dir)
    plots.holdout(holdout, fig_dir)
    plots.top_countries(buys, fig_dir)
    plots.monthly_revenue(lines, fig_dir)

    summary = {
        "raw_rows": len(raw),
        "product_lines": len(lines),
        "purchase_lines": len(buys),
        "return_lines": int(lines["IsReturn"].sum()),
        "customers": len(table),
        "customers_dropped_net_spend_le_0": int(lines["CustomerID"].nunique() - len(table)),
        "net_revenue": round(float(table["MonetaryValue"].sum()), 2),
        "k": chosen_k,
        "silhouette": dict(zip(search.ks, [round(s, 3) for s in search.silhouette])),
        "davies_bouldin": dict(zip(search.ks, [round(s, 3) for s in search.davies_bouldin])),
        "bootstrap_ari_median": round(float(np.median(ari)), 3),
        "bootstrap_ari_p5": round(float(np.percentile(ari, 5)), 3),
        "holdout_cutoff": str(holdout.attrs["cutoff"].date()),
        "holdout_overall_repeat_rate": round(float(holdout.attrs["overall_repeat_rate"]), 3),
    }
    if export_json:
        m = lines.set_index("InvoiceDate")["TotalCost"].resample("MS").sum()
        if lines["InvoiceDate"].max().day < 28:
            m = m.iloc[:-1]  # partial final month
        payload = export.build(
            summary=summary,
            table=table,
            scaled=scaled,
            centers_scaled=model.cluster_centers_,
            search=search,
            prof=prof,
            holdout=holdout,
            ari=ari,
            monthly=m,
        )
        export.write(payload, export_json)
        print(f"Wrote {export_json}")

    print("\nPipeline summary")
    for key, val in summary.items():
        print(f"  {key}: {val}")
    with pd.option_context("display.width", 200, "display.max_colwidth", 50):
        print("\nSegments\n")
        print(prof.round(3).to_string())
        print("\nHoldout validation (segments built before the cutoff, behaviour after it)\n")
        print(holdout.round(3).to_string())
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, help="Path to 'Online Retail.xlsx' (downloaded from UCI if omitted)")
    p.add_argument("--k", type=int, help="Force a number of clusters (default: best silhouette score)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--export-json", type=Path, help="Also write every result the portfolio page shows to this JSON file"
    )
    args = p.parse_args()
    run(args.data, k=args.k, seed=args.seed, export_json=args.export_json)


if __name__ == "__main__":
    main()
