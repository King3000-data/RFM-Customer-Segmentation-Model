import numpy as np
import pandas as pd
import pytest

from rfm_segmentation import data, rfm


@pytest.fixture
def sales():
    rng = np.random.default_rng(0)
    rows = []
    start = pd.Timestamp("2011-01-01")
    # three clear behaviour groups: frequent big spenders, mid, lapsed
    groups = [(range(1, 21), 20, 5, 50.0), (range(21, 61), 6, 60, 15.0), (range(61, 101), 1, 300, 5.0)]
    inv = 1000
    for ids, n_orders, last_gap, price in groups:
        for cid in ids:
            for o in range(n_orders):
                inv += 1
                day = 360 - last_gap - o * 3
                rows.append(
                    {
                        "InvoiceNo": str(inv),
                        "StockCode": "A",
                        "Quantity": int(rng.integers(1, 5)),
                        "InvoiceDate": start + pd.Timedelta(days=day),
                        "UnitPrice": price,
                        "CustomerID": float(cid),
                        "Country": "United Kingdom",
                    }
                )
    df = pd.DataFrame(rows)
    noise = pd.DataFrame(
        [
            {
                "InvoiceNo": "C9999",
                "StockCode": "A",
                "Quantity": -2,
                "InvoiceDate": start,
                "UnitPrice": 5.0,
                "CustomerID": 1.0,
                "Country": "UK",
            },
            {
                "InvoiceNo": "9998",
                "StockCode": "A",
                "Quantity": 1,
                "InvoiceDate": start,
                "UnitPrice": 5.0,
                "CustomerID": np.nan,
                "Country": "UK",
            },
        ]
    )
    return pd.concat([df, noise, df.head(3)], ignore_index=True)


def test_clean_drops_cancellations_missing_ids_and_duplicates(sales):
    out = data.clean(sales)
    assert not out["InvoiceNo"].str.startswith("C").any()
    assert out["CustomerID"].notna().all()
    assert not out.duplicated().any()
    assert (out["TotalCost"] == out["Quantity"] * out["UnitPrice"]).all()


def test_frequency_counts_distinct_orders(sales):
    clean = data.clean(sales)
    # add a second line to an existing invoice: frequency must not change
    extra = clean.iloc[[0]].copy()
    extra["StockCode"] = "B"
    table = rfm.build_rfm(pd.concat([clean, extra]))
    assert table.loc[1, "Frequency"] == 20


def test_recency_is_days_since_last_order(sales):
    table = rfm.build_rfm(data.clean(sales))
    assert table["Recency"].min() >= 1
    assert table.loc[1, "Recency"] < table.loc[100, "Recency"]


def test_pipeline_finds_the_three_groups(sales):
    table = rfm.build_rfm(data.clean(sales))
    scaled = rfm.scale(table)
    search = rfm.choose_k(scaled, k_range=range(2, 6))
    assert search.ks == [2, 3, 4, 5]
    assert search.best_k == 3
    table["Cluster"] = rfm.cluster(scaled, search.best_k)
    table["Segment"] = rfm.name_segments(table)
    assert table.loc[1, "Segment"] == "Champions"
    assert table.loc[100, "Segment"] == "At risk / lapsed"
    prof = rfm.profile(table)
    assert prof["ShareOfCustomers"].sum() == pytest.approx(1.0)


def test_remove_outliers_keeps_normal_rows():
    df = pd.DataFrame({"Quantity": [1, 2, 3, 2, 1000], "UnitPrice": [1.0] * 5, "TotalCost": [1, 2, 3, 2, 1000]})
    out = data.remove_outliers(df)
    assert 1000 not in out["Quantity"].values
    assert len(out) == 4
