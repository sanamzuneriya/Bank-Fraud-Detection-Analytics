"""
data_loader.py — dataset loading, caching and column-mapping utilities.
"""

import os
import io
import pandas as pd
import numpy as np
import streamlit as st
from modules.generate_dataset import generate_transactions

REQUIRED_COLUMNS = [
    "Transaction_ID", "Customer_ID", "Account_ID",
    "Transaction_Date", "Transaction_Time", "Transaction_Amount",
    "Transaction_Type", "Merchant_Name", "Customer_Location",
    "Transaction_Location", "Area", "City", "State", "PIN_Code",
    "Transaction_Status", "Account_Balance", "Device_ID", "IP_Address",
    "Fraud_Status", "Recovery_Status", "Recovered_Amount", "Fraud_Reason",
]

DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data")
SAMPLE_CSV = os.path.join(DATA_DIR, "sample_transactions.csv")


@st.cache_data(show_spinner=False)
def load_sample_data() -> pd.DataFrame:
    """Load or generate the built-in sample dataset."""
    if os.path.exists(SAMPLE_CSV):
        df = pd.read_csv(SAMPLE_CSV, low_memory=False)
    else:
        os.makedirs(DATA_DIR, exist_ok=True)
        df = generate_transactions(10500)
        df.to_csv(SAMPLE_CSV, index=False)
    return _coerce_types(df)


def load_uploaded_data(uploaded_file) -> pd.DataFrame:
    """Read a user-uploaded CSV file without modifying the original."""
    content = uploaded_file.read()
    df = pd.read_csv(io.BytesIO(content), low_memory=False)
    return df


def map_columns(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """
    Rename columns in `df` according to `mapping` = {required_col: uploaded_col}.
    Returns a new DataFrame that does not affect the original upload.
    """
    df_mapped = df.copy()
    rename_map = {v: k for k, v in mapping.items() if v and v != "— skip —"}
    df_mapped = df_mapped.rename(columns=rename_map)
    # Keep only mapped + any already-matching columns
    keep = [c for c in REQUIRED_COLUMNS if c in df_mapped.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df_mapped.columns]
    for m in missing:
        df_mapped[m] = np.nan
    return _coerce_types(df_mapped[REQUIRED_COLUMNS])


def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce sensible dtypes without raising errors."""
    df = df.copy()
    if "Transaction_Amount" in df.columns:
        df["Transaction_Amount"] = pd.to_numeric(df["Transaction_Amount"], errors="coerce")
    if "Recovered_Amount" in df.columns:
        df["Recovered_Amount"] = pd.to_numeric(df["Recovered_Amount"], errors="coerce").fillna(0)
    if "Account_Balance" in df.columns:
        df["Account_Balance"] = pd.to_numeric(df["Account_Balance"], errors="coerce")
    if "Transaction_Date" in df.columns:
        df["Transaction_Date"] = pd.to_datetime(df["Transaction_Date"], errors="coerce")
    if "Transaction_Time" in df.columns:
        df["Transaction_Time"] = df["Transaction_Time"].astype(str)
    if "Fraud_Status" in df.columns:
        df["Fraud_Status"] = df["Fraud_Status"].fillna("Genuine").astype(str)
    if "Recovery_Status" in df.columns:
        df["Recovery_Status"] = df["Recovery_Status"].fillna("N/A").astype(str)
    if "Fraud_Reason" in df.columns:
        df["Fraud_Reason"] = df["Fraud_Reason"].fillna("").astype(str)
    return df


def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary of missing values per column."""
    missing = df.isnull().sum()
    pct     = (missing / len(df) * 100).round(2)
    return pd.DataFrame({"Missing Count": missing, "Missing %": pct})[missing > 0]
