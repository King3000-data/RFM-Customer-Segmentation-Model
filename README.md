# RFM Customer Segmentation with K-Means

[![CI](https://github.com/King3000-data/RFM-Customer-Segmentation-Model/actions/workflows/ci.yml/badge.svg)](https://github.com/King3000-data/RFM-Customer-Segmentation-Model/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-K--Means-orange)

**Which customers should a business reward, keep, or win back?** This project answers that for a UK online retailer: it turns 540,000 raw transactions into Recency, Frequency and Monetary (RFM) features, clusters 4,320 customers with K-Means, names each segment with a recommended action, and then **checks that the segments predict what customers do next**.

![Who drives revenue](figures/segment-share.png)

## Key findings

| Segment | Customers | Days since last order | Orders | Net spend | Share of revenue | Action |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Champions** | 685 (16%) | 8 | 10 | £3,623 | **64%** | Reward: VIP perks, early access, referral asks |
| **Needs attention** | 1,192 (28%) | 52 | 4 | £1,313 | 24% | Re-engage now: personal outreach before they lapse |
| **New / promising** | 803 (19%) | 16 | 2 | £461 | 5% | Convert: a second-order incentive |
| **Lapsed** | 1,640 (38%) | 173 | 1 | £289 | 7% | One low-cost win-back offer, then suppress |

*Medians per segment. Revenue is net of returns.*

- **One customer in six produces almost two thirds of revenue.** Protecting Champions matters more than any acquisition campaign.
- **"Needs attention" is the group to act on first.** These customers have already ordered about four times and spent £1,300, but their last order was almost two months ago. They hold a quarter of revenue.
- **38% of customers have effectively stopped buying.** Most ordered once and haven't returned in almost six months.

## Do the segments mean anything? An out-of-time test

Clusters always look tidy on the data they were fit on, so I hid the last 90 days of data, segmented customers using only what came before (up to 11 September 2011), and then checked what each segment actually did in the hidden 90 days.

![Out-of-time validation](figures/holdout-validation.png)

| Segment (built before the cutoff) | Customers | Ordered again in next 90 days | Avg. spend in next 90 days | Share of next-90-day revenue |
| --- | ---: | ---: | ---: | ---: |
| Champions | 477 | **93%** | £3,163 | **59%** |
| Needs attention | 984 | 67% | £579 | 22% |
| New / promising | 466 | 58% | £453 | 8% |
| Lapsed | 1,432 | 38% | £186 | 10% |

The ranking holds on unseen data: Champions were 2.5 times as likely as Lapsed customers to order again and spent 17 times as much. Fourteen percent of customers (the Champions) produced 59% of the next quarter's revenue.

**Stability.** Refitting K-Means on 30 bootstrap resamples gives a median adjusted Rand index of 0.90 against the full-data clusters (5th percentile 0.76), so the segments are not an artifact of one random start or one sample.

<p align="center">
  <img src="figures/segment-profiles.png" alt="Segment profiles" width="100%">
</p>

<p align="center">
  <img src="figures/customer-map.png" alt="Customers by recency and spend" width="75%">
</p>

## How it works

```
Raw transactions ─► Clean ─────────► RFM table ─► log + standardize ─► choose k ─────────► K-Means ─► named segments ─► validate
   541,909 rows     399,656 lines     4,320 customers                    silhouette +                                  holdout +
                    (incl. returns)                                      Davies-Bouldin                                bootstrap
```

1. **Clean** (`data.py`): drop lines with no customer ID, exact duplicates, non-positive prices, and non-product lines (postage, bank charges, manual adjustments, discounts). Cancellations are kept and flagged as returns.
2. **Build RFM** (`rfm.py`): *Recency* = days since the last order, *Frequency* = number of distinct orders, *Monetary* = total spend **net of returns**. The 42 customers whose returns cancel out their purchases in this window (or who only returned items) are left out.
3. **Scale**: all three features are heavily right-skewed, so they're log-transformed and standardized. The log handles very large customers, so no transactions are thrown away as "outliers".
4. **Choose k**: the elbow, silhouette and Davies-Bouldin index are computed for k = 2…8. k = 2 scores highest but only separates active from lapsed customers. k = 3 and k = 4 tie on silhouette (0.339 each), and k = 4 has the better Davies-Bouldin index (1.01 vs 1.04), so k = 4 is used.
5. **Cluster and name**: K-Means (10 initializations, fixed seed). Each cluster is named from where its center sits: recent or not, and above or below average on orders and spend.
6. **Validate**: the out-of-time test and bootstrap stability check above.

![Choosing k](figures/k-selection.png)

**Limits.** The data covers one year, so "new" can't be separated from "returning after a long gap" for customers whose history starts before December 2010. Silhouette scores around 0.34 mean the segments are useful bands on a continuum, not sharply separated groups, which is typical for customer data.

## Report

A four-page write-up of the results, validation and recommendations: [reports/rfm-customer-segmentation.pdf](reports/rfm-customer-segmentation.pdf).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=src python -m rfm_segmentation.pipeline
```

The dataset is downloaded from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online+retail) on first run. Use `--data path/to/Online\ Retail.xlsx` (or a CSV export with the same columns) to point at a local copy, and `--k 3` to force a cluster count.

Outputs:
- `output/customer_segments.csv`: one row per customer with R, F, M, cluster and segment
- `output/segment_profile.csv`: the segment table above
- `output/holdout_validation.csv`: the out-of-time test
- `output/k_search.csv`: inertia, silhouette and Davies-Bouldin for each k
- `figures/*.png`: every chart in this README
- with `--export-json rfm.json`: every number shown on the [interactive project page](https://portfolio-jk-xi.vercel.app/projects/rfm), including the scaler and cluster centers, so the page's "classify a customer" tool gives the same answer as the model

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests build a synthetic dataset with three known customer groups and check that cleaning flags returns and removes duplicates, anonymous and non-product lines, that returns reduce spend but not order counts, that Frequency counts orders rather than line items, that ties in the k search are broken correctly, that clusters are named by their position, that the holdout and stability checks run, and that the pipeline recovers the three groups and labels them correctly. CI runs them on Python 3.11 and 3.13.

## Project structure

```
src/rfm_segmentation/
  data.py       download, load, clean (returns flagged, non-product lines removed)
  rfm.py        RFM table, scaling, k selection, clustering, naming, holdout and stability checks
  plots.py      README figures
  export.py     JSON export for the portfolio page
  pipeline.py   end-to-end CLI
tests/          pytest suite (synthetic data)
figures/        generated charts
reports/        PDF write-up and its HTML source
```

## Data

Daqing Chen, *Online Retail* (2015), UCI Machine Learning Repository, [doi:10.24432/C5BW33](https://doi.org/10.24432/C5BW33). Licensed CC BY 4.0. These are transactions from a UK-based online gift retailer, December 2010 to December 2011.

## Author

**Jared King**: [portfolio](https://portfolio-jk-xi.vercel.app) · [LinkedIn](https://www.linkedin.com/in/jarednking/)
