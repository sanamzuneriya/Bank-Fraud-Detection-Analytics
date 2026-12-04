"""
case_management.py — in-session fraud case management utilities.
"""

import pandas as pd
import streamlit as st
from datetime import datetime

CASE_COLUMNS = [
    "Case_ID", "Transaction_ID", "Customer_ID", "Amount",
    "Detection_Category", "Fraud_Scenario", "City", "State",
    "Priority", "Investigation_Status", "Recovery_Status",
    "Recovered_Amount", "Investigation_Notes", "Last_Updated",
]

STATUS_OPTIONS = [
    "New",
    "Under Investigation",
    "Customer Verification Pending",
    "Confirmed Fraud",
    "Resolved",
    "Closed",
]


def build_case_registry(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the initial case registry from confirmed fraud + suspicious transactions.
    """
    if "Detection_Category" not in df.columns:
        return pd.DataFrame(columns=CASE_COLUMNS)

    target = df[df["Detection_Category"].isin(["Confirmed Fraud", "Suspicious"])].copy()
    if target.empty:
        return pd.DataFrame(columns=CASE_COLUMNS)

    cases = pd.DataFrame()
    cases["Transaction_ID"]       = target["Transaction_ID"].values
    cases["Customer_ID"]          = target["Customer_ID"].values
    cases["Amount"]               = target["Transaction_Amount"].values
    cases["Detection_Category"]   = target["Detection_Category"].values
    cases["City"]                 = target.get("City",  pd.Series(["Unknown"] * len(target))).values
    cases["State"]                = target.get("State", pd.Series(["Unknown"] * len(target))).values
    cases["Priority"]             = target.get("Risk_Priority", pd.Series(["LOW"] * len(target))).values
    cases["Fraud_Scenario"]       = target.get("Rule_Descriptions", pd.Series([""] * len(target))).values
    cases["Recovery_Status"]      = target.get("Recovery_Status",   pd.Series(["N/A"] * len(target))).values
    cases["Recovered_Amount"]     = target.get("Recovered_Amount",  pd.Series([0.0]  * len(target))).values
    cases["Investigation_Status"] = "New"
    cases["Investigation_Notes"]  = ""
    cases["Last_Updated"]         = datetime.now().strftime("%Y-%m-%d %H:%M")
    cases["Case_ID"]              = ["CASE" + str(i + 1).zfill(6) for i in range(len(cases))]

    return cases[CASE_COLUMNS].reset_index(drop=True)


def filter_cases(
    cases_df: pd.DataFrame,
    txn_id: str = "",
    customer_id: str = "",
    city: str = "",
    state: str = "",
    category: str = "",
    status: str = "",
) -> pd.DataFrame:
    df = cases_df.copy()
    if txn_id:
        df = df[df["Transaction_ID"].str.contains(txn_id, case=False, na=False)]
    if customer_id:
        df = df[df["Customer_ID"].str.contains(customer_id, case=False, na=False)]
    if city:
        df = df[df["City"].str.contains(city, case=False, na=False)]
    if state:
        df = df[df["State"].str.contains(state, case=False, na=False)]
    if category:
        df = df[df["Detection_Category"] == category]
    if status:
        df = df[df["Investigation_Status"] == status]
    return df


def update_case_status(cases_df: pd.DataFrame, case_id: str, new_status: str, notes: str = "") -> pd.DataFrame:
    mask = cases_df["Case_ID"] == case_id
    if mask.any():
        cases_df.loc[mask, "Investigation_Status"] = new_status
        cases_df.loc[mask, "Last_Updated"]         = datetime.now().strftime("%Y-%m-%d %H:%M")
        if notes:
            existing = cases_df.loc[mask, "Investigation_Notes"].values[0]
            ts = datetime.now().strftime("%Y-%m-%d %H:%M")
            updated = f"{existing}\n[{ts}] {notes}".strip()
            cases_df.loc[mask, "Investigation_Notes"] = updated
    return cases_df


def case_summary_stats(cases_df: pd.DataFrame) -> dict:
    if cases_df.empty:
        return {}
    total    = len(cases_df)
    by_status = cases_df["Investigation_Status"].value_counts().to_dict()
    by_prio   = cases_df["Priority"].value_counts().to_dict()
    return {
        "total_cases"    : total,
        "by_status"      : by_status,
        "by_priority"    : by_prio,
        "open_cases"     : total - by_status.get("Closed", 0) - by_status.get("Resolved", 0),
        "high_priority"  : by_prio.get("HIGH", 0),
    }
