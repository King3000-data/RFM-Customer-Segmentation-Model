"""End-to-end pipeline: download -> clean -> RFM -> K-Means -> segments -> charts.

Run with:  python -m rfm_segmentation.pipeline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import data, plots
from . import rfm as rfm_mod

ROOT = Path(__file__).resolve().parents[2]


def run(
    raw_path: Path | None = None,
    out_dir: Path = ROOT / "output",
    fig_dir: Path = ROOT / "figures",
    k: int | None = None,
    seed: int = 42,
) -> dict:
    raw_path = raw_path or data.download(ROOT / "data")
    raw = data.load_raw(raw_path)
    sales = data.clean(raw)
    trimmed = data.remove_outliers(sales)

    table = rfm_mod.build_rfm(trimmed)
    scaled = rfm_mod.scale(table)
    search = rfm_mod.choose_k(scaled, seed=seed)
    chosen_k = k or search.best_k
    table["Cluster"] = rfm_mod.cluster(scaled, chosen_k, seed=seed)
    table["Segment"] = rfm_mod.name_segments(table)
    prof = rfm_mod.profile(table)

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "customer_segments.csv")
    prof.to_csv(out_dir / "segment_profile.csv")

    plots.k_selection(search, fig_dir)
    plots.segment_profiles(table, fig_dir)
    plots.segment_share(prof, fig_dir)
    plots.scatter(table, fig_dir)
    plots.top_countries(sales, fig_dir)
    plots.monthly_revenue(sales, fig_dir)

    summary = {
        "raw_rows": len(raw),
        "clean_rows": len(sales),
        "rows_after_outliers": len(trimmed),
        "customers": len(table),
        "k": chosen_k,
        "silhouette": dict(zip(search.ks, [round(s, 3) for s in search.silhouette])),
    }
    print("\nPipeline summary")
    for key, val in summary.items():
        print(f"  {key}: {val}")
    print("\nSegments\n")
    with pd.option_context("display.width", 160, "display.max_colwidth", 60):
        print(prof.round(2).to_string())
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, help="Path to 'Online Retail.xlsx' (downloaded from UCI if omitted)")
    p.add_argument("--k", type=int, help="Force a number of clusters (default: best silhouette score)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run(args.data, k=args.k, seed=args.seed)


if __name__ == "__main__":
    main()
