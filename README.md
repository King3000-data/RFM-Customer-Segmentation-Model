# RFM Customer Segmentation with K-Means

[![CI](https://github.com/King3000-data/RFM-Customer-Segmentation-Model/actions/workflows/ci.yml/badge.svg)](https://github.com/King3000-data/RFM-Customer-Segmentation-Model/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-K--Means-orange)

**Which customers should a business reward, keep, or win back?** This project answers that for a UK online retailer: it turns 540,000 raw transactions into Recency, Frequency and Monetary (RFM) features, clusters 4,146 customers with K-Means, and names each segment with a recommended action.

![Who drives revenue](figures/segment-share.png)

## Key findings

| Segment | Customers | Avg. days since last order | Avg. orders | Avg. spend | Share of revenue | Action |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Champions** | 782 (19%) | 15 | 11.4 | £2,595 | **58%** | Reward: VIP perks, early access, referral asks |
| **Loyal** | 1,641 (40%) | 48 | 3.1 | £695 | 33% | Retain: loyalty points, bundles, thank-yous |
| **At risk / lapsed** | 1,723 (42%) | 170 | 1.3 | £195 | 10% | Win back with one strong offer, then suppress |

- **One customer in five produces well over half of revenue.** Protecting Champions matters more than any acquisition campaign.
- **42% of customers have effectively stopped buying.** They averaged one order and haven't returned in almost six months.
- The Loyal middle is the growth lever. Moving a fraction of them to Champion-level frequency has the largest upside.

<p align="center">
  <img src="figures/segment-profiles.png" alt="Segment profiles" width="100%">
</p>

<p align="center">
  <img src="figures/customer-map.png" alt="Customers by recency and spend" width="70%">
</p>

## How it works

```
Raw transactions ─► Clean ─► Trim outliers ─► RFM table ─► log + standardize ─► choose k ─► K-Means ─► named segments
   541,909 rows     392,692    319,806 rows     4,146 customers                    silhouette              + charts
```

1. **Clean** (`data.py`): drop lines with no customer ID, exact duplicates, cancelled invoices (`C…`) and non-positive quantities or prices.
2. **Trim outliers**: Tukey fences (1.5 × IQR) on quantity, unit price and line total, so bulk wholesale orders don't dominate the clusters.
3. **Build RFM** (`rfm.py`): *Recency* = days since last order, *Frequency* = number of distinct invoices, *Monetary* = total spend.
4. **Scale**: all three features are heavily right-skewed, so they're log-transformed and then standardized.
5. **Choose k**: the elbow (inertia) and the silhouette score are computed for k = 3…8, and the best silhouette wins. k = 2 is excluded because it only separates "active" from "lapsed", which is too coarse to act on.
6. **Cluster and name**: K-Means with a fixed seed. Each cluster is ranked on mean R, F and M and given a business name and action.

![Choosing k](figures/k-selection.png)

## Report

A four-page write-up of the results and recommendations: [reports/rfm-customer-segmentation.pdf](reports/rfm-customer-segmentation.pdf).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=src python -m rfm_segmentation.pipeline
```

The dataset is downloaded from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online+retail) on first run. Use `--data path/to/Online\ Retail.xlsx` to point at a local copy, and `--k 4` to force a cluster count.

Outputs:
- `output/customer_segments.csv`: one row per customer with R, F, M, cluster and segment
- `output/segment_profile.csv`: the table above
- `figures/*.png`: every chart in this README

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests build a synthetic dataset with three known customer groups and check that cleaning removes cancellations, duplicates and anonymous lines, that Frequency counts orders rather than line items, and that the pipeline recovers the three groups and labels them correctly. CI runs them on Python 3.11 and 3.13.

## Project structure

```
src/rfm_segmentation/
  data.py       download, load, clean, outlier trimming
  rfm.py        RFM table, scaling, k selection, clustering, segment naming
  plots.py      README figures
  pipeline.py   end-to-end CLI
tests/          pytest suite (synthetic data)
figures/        generated charts
```

## Data

Daqing Chen, *Online Retail* (2015), UCI Machine Learning Repository, [doi:10.24432/C5BW33](https://doi.org/10.24432/C5BW33). Licensed CC BY 4.0. These are transactions from a UK-based online gift retailer, December 2010 to December 2011.

## Author

**Jared King**: [portfolio](https://portfolio-jk-xi.vercel.app) · [LinkedIn](https://www.linkedin.com/in/jarednking/)
