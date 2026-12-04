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


# Stock codes that are fees, postage, manual adjustments or discounts rather than products.
NON_PRODUCT_CODES = {"POST", "DOT", "C2", "M", "D", "CRUK", "BANK CHARGES", "PADS", "AMAZONFEE", "B", "S"}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return attributable product lines, one row per invoice line, with TotalCost and IsReturn columns.

    - drops lines with no CustomerID (cannot be attributed to a customer)
    - drops exact duplicate lines
    - drops non-product lines (postage, fees, manual adjustments, discounts)
    - drops lines with a non-positive unit price
    - keeps cancellations (InvoiceNo starting with "C", negative quantity) flagged as IsReturn,
      so spend can be measured net of returns
    """
    out = df.dropna(subset=["CustomerID"]).drop_duplicates().copy()
    out["InvoiceNo"] = out["InvoiceNo"].astype(str)
    out["StockCode"] = out["StockCode"].astype(str).str.strip().str.upper()
    out = out[~out["StockCode"].isin(NON_PRODUCT_CODES)]
    out = out[(out["UnitPrice"] > 0) & (out["Quantity"] != 0)]
    out["IsReturn"] = out["InvoiceNo"].str.startswith("C") | (out["Quantity"] < 0)
    out["CustomerID"] = out["CustomerID"].astype(int)
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"])
    out["TotalCost"] = out["Quantity"] * out["UnitPrice"]
    return out.reset_index(drop=True)


def purchases(lines: pd.DataFrame) -> pd.DataFrame:
    """Completed purchase lines only (no returns)."""
    return lines[~lines["IsReturn"]]
