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


def test_clean_flags_returns_and_drops_missing_ids_and_duplicates(sales):
    out = data.clean(sales)
    assert out.loc[out["InvoiceNo"].str.startswith("C"), "IsReturn"].all()
    assert not data.purchases(out)["InvoiceNo"].str.startswith("C").any()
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


def test_returns_reduce_spend_but_not_orders(sales):
    table = rfm.build_rfm(data.clean(sales))
    # customer 1: 20 orders at £50 x qty, minus one returned line of 2 x £5
    buys = data.purchases(data.clean(sales))
    gross = buys.loc[buys["CustomerID"] == 1, "TotalCost"].sum()
    assert table.loc[1, "MonetaryValue"] == pytest.approx(gross - 10)
    assert table.loc[1, "Frequency"] == 20


def test_non_product_lines_and_fully_returned_customers_are_dropped(sales):
    extra = pd.DataFrame(
        [
            {**sales.iloc[0].to_dict(), "InvoiceNo": "7001", "StockCode": "POST", "CustomerID": 2.0},
            {**sales.iloc[0].to_dict(), "InvoiceNo": "7002", "Quantity": 3, "CustomerID": 500.0},
            {**sales.iloc[0].to_dict(), "InvoiceNo": "C7003", "Quantity": -3, "CustomerID": 500.0},
        ]
    )
    lines = data.clean(pd.concat([sales, extra], ignore_index=True))
    assert "POST" not in set(lines["StockCode"])
    assert 500 not in rfm.build_rfm(lines).index


def test_pipeline_finds_the_three_groups(sales):
    table = rfm.build_rfm(data.clean(sales))
    scaled = rfm.scale(table)
    search = rfm.choose_k(scaled, k_range=range(2, 6))
    assert search.ks == [2, 3, 4, 5]
    assert search.best_k == 3
    assert len(search.davies_bouldin) == 4
    table["Cluster"] = rfm.cluster(scaled, search.best_k)
    table["Segment"] = rfm.name_segments(table, scaled)
    assert table.loc[1, "Segment"] == "Champions"
    assert table.loc[100, "Segment"] == "Lapsed"
    prof = rfm.profile(table)
    assert prof["ShareOfCustomers"].sum() == pytest.approx(1.0)


def test_choose_k_breaks_silhouette_ties_with_davies_bouldin(monkeypatch):
    sil = {2: 0.5, 3: 0.40, 4: 0.398, 5: 0.30}
    dbi = {2: 0.8, 3: 1.10, 4: 1.00, 5: 0.90}
    monkeypatch.setattr(rfm, "silhouette_score", lambda X, labels: sil[len(set(labels))])
    monkeypatch.setattr(rfm, "davies_bouldin_score", lambda X, labels: dbi[len(set(labels))])
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(60, 3)), columns=rfm.FEATURES)
    assert rfm.choose_k(X, k_range=range(2, 6)).best_k == 4  # 3 and 4 tie; 4 has the lower DB index
    assert rfm.choose_k(X, k_range=range(2, 6), tol=0.0).best_k == 3


def test_name_clusters_by_quadrant():
    scaled = pd.DataFrame(
        {"Recency": [-1, -1, 1, 1], "Frequency": [1, -1, 1, -1], "MonetaryValue": [1, -1, 1, -1]}, dtype=float
    )
    names = rfm.name_clusters(scaled, [0, 1, 2, 3])
    assert names == {0: "Champions", 1: "New / promising", 2: "Needs attention", 3: "Lapsed"}


def test_holdout_validation_ranks_segments(sales):
    lines = data.clean(sales)
    val = rfm.holdout_validation(lines, k=3, holdout_days=30)
    assert set(val.index) <= set(rfm.ACTIONS)
    assert val["RepeatRate"].between(0, 1).all()
    assert val["ShareOfFutureRevenue"].sum() == pytest.approx(1.0)


def test_stability_is_high_for_clear_groups(sales):
    scaled = rfm.scale(rfm.build_rfm(data.clean(sales)))
    assert np.median(rfm.stability(scaled, 3, n_boot=5)) > 0.9


def test_export_reproduces_cluster_assignments(sales, tmp_path):
    from rfm_segmentation import export

    lines = data.clean(sales)
    table = rfm.build_rfm(lines)
    scaled = rfm.scale(table)
    search = rfm.choose_k(scaled, k_range=range(2, 5))
    model = rfm.fit(scaled, 3)
    table["Cluster"] = model.labels_
    table["Segment"] = rfm.name_segments(table, scaled)
    prof = rfm.profile(table)
    hold = rfm.holdout_validation(lines, k=3, holdout_days=30)
    payload = export.build(
        summary={"customers": len(table)},
        table=table,
        scaled=scaled,
        centers_scaled=model.cluster_centers_,
        search=search,
        prof=prof,
        holdout=hold,
        ari=np.array([1.0, 0.9]),
        monthly=lines.set_index("InvoiceDate")["TotalCost"].resample("MS").sum(),
    )
    export.write(payload, tmp_path / "rfm.json")
    # A visitor's browser classifies a customer with only the exported scaler and centers;
    # that must agree with K-Means for every customer.
    mean, std = np.array(payload["scaler"]["mean"]), np.array(payload["scaler"]["std"])
    centers = np.array([c["scaled"] for c in payload["centers"]])
    names = [c["segment"] for c in payload["centers"]]
    order = [s["name"] for s in payload["segments"]]
    rows = np.array(payload["customers"]["rows"], dtype=float)
    x = (np.log1p(rows[:, :3]) - mean) / std
    nearest = ((x[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
    assert [names[i] for i in nearest] == [order[int(i)] for i in rows[:, 3]]
    assert sum(s["shareCustomers"] for s in payload["segments"]) == pytest.approx(1, abs=1e-3)
