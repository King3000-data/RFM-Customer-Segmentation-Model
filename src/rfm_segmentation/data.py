"""Load and clean the UCI Online Retail dataset."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
RAW_NAME = "Online Retail.xlsx"


def download(data_dir: Path) -> Path:
    """Download the dataset from the UCI repository if it is not already present."""
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / RAW_NAME
    if target.exists():
        return target
    print(f"Downloading dataset from {UCI_URL} ...")
    with urllib.request.urlopen(UCI_URL, timeout=120) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extract(RAW_NAME, data_dir)
    return target


def load_raw(path: Path) -> pd.DataFrame:
    """Read the raw Excel file (or a CSV with the same columns)."""
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, parse_dates=["InvoiceDate"])
    return pd.read_excel(path, parse_dates=["InvoiceDate"])


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return completed sales only, one row per invoice line, with a TotalCost column.

    - drops lines with no CustomerID (cannot be attributed to a customer)
    - drops exact duplicate lines
    - drops cancellations (InvoiceNo starting with "C") and non-positive quantities or prices
    """
    out = df.dropna(subset=["CustomerID"]).drop_duplicates().copy()
    out["InvoiceNo"] = out["InvoiceNo"].astype(str)
    out = out[~out["InvoiceNo"].str.startswith("C")]
    out = out[(out["Quantity"] > 0) & (out["UnitPrice"] > 0)]
    out["CustomerID"] = out["CustomerID"].astype(int)
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"])
    out["TotalCost"] = out["Quantity"] * out["UnitPrice"]
    return out.reset_index(drop=True)


def remove_outliers(df: pd.DataFrame, columns=("Quantity", "UnitPrice", "TotalCost"), k: float = 1.5) -> pd.DataFrame:
    """Drop rows outside the Tukey fences (Q1 - k*IQR, Q3 + k*IQR) for each column in turn."""
    out = df
    for col in columns:
        q1, q3 = out[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        out = out[out[col].between(q1 - k * iqr, q3 + k * iqr)]
    return out.reset_index(drop=True)
