"""
customer_analysis.py — per-customer fraud and transaction intelligence.
Includes MOD-17 (RFM segmentation), MOD-18 (behavioral deviation), MOD-19 (merchant risk).
"""

import pandas as pd
import numpy as np
import re


def customer_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "Customer_ID" not in df.columns:
        return pd.DataFrame()
    has_cat = "Detection_Category" in df.columns
    all_txns = df.groupby("Customer_ID").agg(
        Total_Transactions = ("Transaction_ID", "count"),
        Total_Amount       = ("Transaction_Amount", "sum"),
        Avg_Amount         = ("Transaction_Amount", "mean"),
    ).reset_index()
    if has_cat:
        fraud_txns = df[df["Detection_Category"] == "Confirmed Fraud"].groupby("Customer_ID").agg(
            Fraud_Count  = ("Transaction_ID", "count"),
            Fraud_Amount = ("Transaction_Amount", "sum"),
            Recovered    = ("Recovered_Amount", "sum"),
        ).reset_index()
        susp_txns = df[df["Detection_Category"] == "Suspicious"].groupby("Customer_ID").agg(
            Suspicious_Count = ("Transaction_ID", "count"),
        ).reset_index()
    else:
        fraud_txns = df[df["Fraud_Status"] == "Fraud"].groupby("Customer_ID").agg(
            Fraud_Count  = ("Transaction_ID", "count"),
            Fraud_Amount = ("Transaction_Amount", "sum"),
            Recovered    = ("Recovered_Amount", "sum"),
        ).reset_index()
        susp_txns = df[df["Fraud_Status"] == "Suspicious"].groupby("Customer_ID").agg(
            Suspicious_Count = ("Transaction_ID", "count"),
        ).reset_index()

    result = (
        all_txns
        .merge(fraud_txns, on="Customer_ID", how="left")
        .merge(susp_txns,  on="Customer_ID", how="left")
        .fillna(0)
    )
    result["Fraud_Count"]      = result["Fraud_Count"].astype(int)
    result["Suspicious_Count"] = result["Suspicious_Count"].astype(int)
    result["Unrecovered"]      = result["Fraud_Amount"] - result["Recovered"]
    result["Fraud_Rate_%"]     = (result["Fraud_Count"] / result["Total_Transactions"] * 100).round(2)

    if "Transaction_Type" in df.columns:
        channel = df.groupby("Customer_ID")["Transaction_Type"].agg(
            lambda x: x.value_counts().index[0] if len(x) > 0 else "N/A"
        ).reset_index()
        channel.columns = ["Customer_ID", "Top_Channel"]
        result = result.merge(channel, on="Customer_ID", how="left")

    for col in ["Avg_Amount", "Total_Amount", "Fraud_Amount", "Recovered", "Unrecovered"]:
        if col in result.columns:
            result[col] = result[col].round(2)
    return result.sort_values("Fraud_Count", ascending=False)


def get_customer_transactions(df: pd.DataFrame, customer_id: str) -> pd.DataFrame:
    cust_df = df[df["Customer_ID"] == customer_id].copy()
    cust_df = cust_df.sort_values("Transaction_Date")
    if "Account_ID" in cust_df.columns:
        cust_df["Account_ID"] = cust_df["Account_ID"].apply(_mask_account)
    return cust_df


def _mask_account(acc: str) -> str:
    if pd.isna(acc) or not str(acc).strip():
        return "****"
    s = str(acc)
    if len(s) <= 4:
        return "****"
    return s[:3] + "*" * (len(s) - 6) + s[-3:]


def high_risk_customers(df: pd.DataFrame, min_fraud: int = 2) -> pd.DataFrame:
    summary = customer_summary(df)
    return summary[summary["Fraud_Count"] >= min_fraud].reset_index(drop=True)


def customer_timeline(df: pd.DataFrame, customer_id: str) -> pd.DataFrame:
    cust_df = get_customer_transactions(df, customer_id)
    if cust_df.empty:
        return cust_df
    cols = ["Transaction_Date", "Transaction_Time", "Transaction_Amount",
            "Transaction_Type", "Merchant_Name", "Transaction_Status",
            "Detection_Category" if "Detection_Category" in cust_df.columns else "Fraud_Status",
            "City", "State"]
    return cust_df[[c for c in cols if c in cust_df.columns]]


# ── MOD-17: RFM Customer Risk Segmentation ───────────────────────────────────

def rfm_segmentation(df: pd.DataFrame) -> pd.DataFrame:
    """
    MOD-17: Score each customer using Recency, Frequency, Monetary dimensions.
    Returns per-customer RFM scores and risk segment labels.
    R_Score: 5=most recent (low recency days), 1=least recent
    F_Score: 5=highest frequency, 1=lowest
    M_Score: 5=highest monetary, 1=lowest
    """
    if "Customer_ID" not in df.columns or "Transaction_Date" not in df.columns:
        return pd.DataFrame()

    ref_date = df["Transaction_Date"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("Customer_ID").agg(
        Last_Transaction = ("Transaction_Date", "max"),
        Frequency        = ("Transaction_ID", "count"),
        Monetary         = ("Transaction_Amount", "sum"),
    ).reset_index()
    rfm["Recency"] = (ref_date - rfm["Last_Transaction"]).dt.days

    n = len(rfm)
    if n < 5:
        rfm["R_Score"] = 3
        rfm["F_Score"] = 3
        rfm["M_Score"] = 3
    else:
        # qcut with duplicates='drop' to handle skewed distributions
        try:
            rfm["R_Score"] = pd.qcut(rfm["Recency"], q=5, labels=[5, 4, 3, 2, 1], duplicates="drop").astype(int)
        except Exception:
            rfm["R_Score"] = 3
        try:
            rfm["F_Score"] = pd.qcut(rfm["Frequency"], q=5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)
        except Exception:
            rfm["F_Score"] = 3
        try:
            rfm["M_Score"] = pd.qcut(rfm["Monetary"], q=5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)
        except Exception:
            rfm["M_Score"] = 3

    rfm["RFM_Score"]   = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
    rfm["RFM_Segment"] = rfm["RFM_Score"].apply(_rfm_segment)
    rfm["Monetary"]    = rfm["Monetary"].round(2)
    return rfm.sort_values("RFM_Score", ascending=False)


def _rfm_segment(score: int) -> str:
    if score >= 13:
        return "Premium High-Exposure"
    elif score >= 10:
        return "Active Mid-Risk"
    elif score >= 7:
        return "Moderate Activity"
    elif score >= 4:
        return "Low Activity"
    else:
        return "Dormant / Inactive"


# ── MOD-18: Customer Behavioral Deviation Scoring ────────────────────────────

def behavioral_deviation_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    MOD-18: Per-transaction deviation from customer's rolling 30-day baseline.
    Deviation_Score = (Amount - 30d_mean) / 30d_std
    Score > 3.0  -> Extreme deviation
    Score > 2.0  -> Significant deviation
    Score > 1.5  -> Mild deviation
    """
    if "Customer_ID" not in df.columns or "Transaction_Date" not in df.columns:
        return pd.DataFrame()

    df = df.copy().sort_values(["Customer_ID", "Transaction_Date"])
    df["Transaction_Date"] = pd.to_datetime(df["Transaction_Date"])

    results = []
    for cid, grp in df.groupby("Customer_ID"):
        grp = grp.sort_values("Transaction_Date").copy()
        # Compute rolling 30-day stats (excluding current transaction via shift)
        grp["_roll_mean"] = (grp["Transaction_Amount"]
                             .shift(1)
                             .rolling(window=30, min_periods=3)
                             .mean())
        grp["_roll_std"]  = (grp["Transaction_Amount"]
                             .shift(1)
                             .rolling(window=30, min_periods=3)
                             .std())
        grp["Deviation_Score"] = (
            (grp["Transaction_Amount"] - grp["_roll_mean"]) / grp["_roll_std"].replace(0, np.nan)
        ).round(3)
        grp["Deviation_Band"] = grp["Deviation_Score"].apply(_deviation_band)
        results.append(grp)

    result = pd.concat(results).drop(columns=["_roll_mean", "_roll_std"], errors="ignore")
    return result


def _deviation_band(score) -> str:
    if pd.isna(score):
        return "Insufficient History"
    score = abs(score)
    if score >= 3.0:
        return "Extreme"
    elif score >= 2.0:
        return "Significant"
    elif score >= 1.5:
        return "Mild"
    else:
        return "Normal"


# ── MOD-19: Merchant Risk Profiling ──────────────────────────────────────────

def merchant_risk_profile(df: pd.DataFrame) -> pd.DataFrame:
    """
    MOD-19: Score each merchant by their association with fraud transactions.
    High: Fraud_Rate_% > 15% OR Unique_Victims >= 3
    Medium: Fraud_Rate_% 5-15%
    Low: Fraud_Rate_% < 5%
    """
    if "Merchant_Name" not in df.columns:
        return pd.DataFrame()

    has_cat  = "Detection_Category" in df.columns
    fraud_df = df[df["Detection_Category"] == "Confirmed Fraud"] if has_cat else df[df["Fraud_Status"] == "Fraud"]

    total = df.groupby("Merchant_Name").agg(
        Total_Txns    = ("Transaction_ID", "count"),
        Total_Amount  = ("Transaction_Amount", "sum"),
        Unique_Customers = ("Customer_ID", "nunique"),
    ).reset_index()

    if fraud_df.empty:
        total["Fraud_Txns"]       = 0
        total["Fraud_Amount"]     = 0.0
        total["Unique_Victims"]   = 0
        total["Fraud_Rate_%"]     = 0.0
        total["Risk_Level"]       = "Low"
        return total

    fraud_agg = fraud_df.groupby("Merchant_Name").agg(
        Fraud_Txns    = ("Transaction_ID", "count"),
        Fraud_Amount  = ("Transaction_Amount", "sum"),
        Unique_Victims = ("Customer_ID", "nunique"),
    ).reset_index()

    result = total.merge(fraud_agg, on="Merchant_Name", how="left").fillna(0)
    result["Fraud_Txns"]    = result["Fraud_Txns"].astype(int)
    result["Unique_Victims"]= result["Unique_Victims"].astype(int)
    result["Fraud_Rate_%"]  = (result["Fraud_Txns"] / result["Total_Txns"] * 100).round(2)
    result["Avg_Fraud_Amt"] = (result["Fraud_Amount"] / result["Fraud_Txns"].replace(0, np.nan)).round(2).fillna(0)
    result["Risk_Level"]    = result.apply(
        lambda r: "High" if (r["Fraud_Rate_%"] > 15 or r["Unique_Victims"] >= 3)
        else ("Medium" if r["Fraud_Rate_%"] >= 5 else "Low"),
        axis=1
    )
    return result.sort_values("Fraud_Rate_%", ascending=False)
