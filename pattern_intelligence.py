"""
pattern_intelligence.py — Fraud pattern intelligence module (new).
Covers: rule co-occurrence, amount clustering, card-testing (progressive amounts),
        merchant fraud network, fraud signatures, velocity metrics.
"""

import pandas as pd
import numpy as np
from datetime import timedelta


def amount_clustering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group Transaction_Amount into fixed-width bins and identify clusters
    with disproportionately high fraud rates.
    """
    if "Transaction_Amount" not in df.columns:
        return pd.DataFrame()
    has_cat  = "Detection_Category" in df.columns
    fraud_df = df[df["Detection_Category"] == "Confirmed Fraud"] if has_cat else df[df["Fraud_Status"] == "Fraud"]

    bins   = [0, 500, 1000, 5000, 10000, 50000, 100000, 500000, float("inf")]
    labels = ["0-500", "500-1K", "1K-5K", "5K-10K", "10K-50K", "50K-100K", "100K-500K", "500K+"]

    df    = df.copy()
    fraud_df = fraud_df.copy()
    df["_bin"]       = pd.cut(df["Transaction_Amount"],    bins=bins, labels=labels, right=False)
    fraud_df["_bin"] = pd.cut(fraud_df["Transaction_Amount"], bins=bins, labels=labels, right=False)

    total = df.groupby("_bin").agg(
        Total_Txns   = ("Transaction_ID", "count"),
        Avg_Amount   = ("Transaction_Amount", "mean"),
    )
    fraud = fraud_df.groupby("_bin").agg(
        Fraud_Txns   = ("Transaction_ID", "count"),
        Fraud_Amount = ("Transaction_Amount", "sum"),
    )
    result = total.join(fraud, how="left").fillna(0).reset_index()
    result.columns = ["Amount_Range", "Total_Txns", "Avg_Amount", "Fraud_Txns", "Fraud_Amount"]
    result["Fraud_Txns"]   = result["Fraud_Txns"].astype(int)
    result["Fraud_Rate_%"] = (result["Fraud_Txns"] / result["Total_Txns"].replace(0, np.nan) * 100).round(2).fillna(0)
    result["Avg_Amount"]   = result["Avg_Amount"].round(2)
    result["Fraud_Amount"] = result["Fraud_Amount"].round(2)
    return result


def progressive_amount_detection(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect card-testing fraud: same customer, monotonically increasing amounts
    within a 24-hour window (minimum 3 transactions).
    Returns flagged customer-day pairs with transaction details.
    """
    if "Customer_ID" not in df.columns or "Transaction_Date" not in df.columns:
        return pd.DataFrame()

    df = df.copy()
    df["Transaction_Date"] = pd.to_datetime(df["Transaction_Date"])
    df["_date"]            = df["Transaction_Date"].dt.date
    df_sorted              = df.sort_values(["Customer_ID", "_date", "Transaction_Date"])

    flagged_rows = []
    for (cid, day), grp in df_sorted.groupby(["Customer_ID", "_date"]):
        if len(grp) < 3:
            continue
        amts = grp["Transaction_Amount"].tolist()
        # Check strictly increasing sequence of length >= 3
        longest = 1
        current = 1
        for i in range(1, len(amts)):
            if amts[i] > amts[i - 1]:
                current += 1
                longest = max(longest, current)
            else:
                current = 1
        if longest >= 3:
            grp = grp.copy()
            grp["Pattern"]       = "Progressive Amount"
            grp["Sequence_Len"]  = longest
            flagged_rows.append(grp)

    if not flagged_rows:
        return pd.DataFrame()
    result = pd.concat(flagged_rows)
    return result.drop(columns=["_date"], errors="ignore").reset_index(drop=True)


def merchant_fraud_network(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify merchants associated with multiple fraud victims.
    High-risk: Unique_Fraud_Customers >= 3 OR Fraud_Rate_% > 20.
    """
    if "Merchant_Name" not in df.columns:
        return pd.DataFrame()
    has_cat  = "Detection_Category" in df.columns
    fraud_df = df[df["Detection_Category"] == "Confirmed Fraud"] if has_cat else df[df["Fraud_Status"] == "Fraud"]

    total = df.groupby("Merchant_Name")["Transaction_ID"].count().rename("Total_Txns")
    if fraud_df.empty:
        return pd.DataFrame()

    fraud_net = fraud_df.groupby("Merchant_Name").agg(
        Fraud_Cases           = ("Transaction_ID", "count"),
        Fraud_Amount          = ("Transaction_Amount", "sum"),
        Unique_Fraud_Customers= ("Customer_ID", "nunique"),
    )
    result = pd.concat([total, fraud_net], axis=1).fillna(0).reset_index()
    result.columns = ["Merchant_Name", "Total_Txns", "Fraud_Cases", "Fraud_Amount", "Unique_Fraud_Customers"]
    result["Fraud_Rate_%"]  = (result["Fraud_Cases"] / result["Total_Txns"] * 100).round(2)
    result["Network_Risk"]  = result.apply(
        lambda r: "HIGH" if (r["Unique_Fraud_Customers"] >= 3 or r["Fraud_Rate_%"] > 20)
        else ("MEDIUM" if r["Fraud_Rate_%"] > 10 else "LOW"),
        axis=1
    )
    return result.sort_values("Unique_Fraud_Customers", ascending=False)


def fraud_signature_patterns(df: pd.DataFrame, min_freq: int = 5) -> pd.DataFrame:
    """
    Identify common multi-rule fraud signatures from co-occurrence.
    A signature is a set of 2+ rules that co-occur in >= min_freq transactions.
    """
    if "Detected_Rules" not in df.columns:
        return pd.DataFrame()
    flagged = df[df["Detected_Rules"] != ""].copy()
    if flagged.empty:
        return pd.DataFrame()

    # Parse rule combinations as sorted tuples
    sig_counts: dict = {}
    sig_amounts: dict = {}
    for _, row in flagged.iterrows():
        rules = tuple(sorted(r.strip() for r in str(row["Detected_Rules"]).split(";") if r.strip()))
        if len(rules) >= 2:
            sig_counts[rules]  = sig_counts.get(rules, 0) + 1
            sig_amounts[rules] = sig_amounts.get(rules, 0.0) + float(row.get("Transaction_Amount", 0))

    rows = [
        {"Signature"           : " + ".join(sig),
         "Rules_Count"         : len(sig),
         "Occurrences"         : cnt,
         "Total_Exposure"      : round(sig_amounts[sig], 2)}
        for sig, cnt in sig_counts.items()
        if cnt >= min_freq
    ]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Occurrences", ascending=False).reset_index(drop=True)


def velocity_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-customer transaction velocity metrics.
    Returns: avg_txns_per_day, peak_txns_per_day, avg_amount_per_day,
             avg_gap_minutes, min_gap_minutes.
    """
    if "Customer_ID" not in df.columns or "Transaction_Date" not in df.columns:
        return pd.DataFrame()

    df = df.copy()
    df["Transaction_Date"] = pd.to_datetime(df["Transaction_Date"])
    df["_date"]            = df["Transaction_Date"].dt.date

    rows = []
    for cid, grp in df.groupby("Customer_ID"):
        grp_sorted = grp.sort_values("Transaction_Date")
        # Daily txn counts
        daily_counts = grp_sorted.groupby("_date")["Transaction_ID"].count()
        avg_daily    = round(float(daily_counts.mean()), 2)
        peak_daily   = int(daily_counts.max())
        avg_daily_amt= round(float(grp_sorted.groupby("_date")["Transaction_Amount"].sum().mean()), 2)

        # Inter-transaction gap
        timestamps  = grp_sorted["Transaction_Date"].tolist()
        if len(timestamps) >= 2:
            gaps        = [(timestamps[i] - timestamps[i-1]).total_seconds() / 60 for i in range(1, len(timestamps))]
            avg_gap     = round(float(np.mean(gaps)), 2)
            min_gap     = round(float(min(gaps)), 2)
        else:
            avg_gap = None
            min_gap = None

        rows.append({
            "Customer_ID"        : cid,
            "Total_Txns"         : len(grp),
            "Avg_Txns_per_Day"   : avg_daily,
            "Peak_Txns_per_Day"  : peak_daily,
            "Avg_Daily_Amount"   : avg_daily_amt,
            "Avg_Gap_Minutes"    : avg_gap,
            "Min_Gap_Minutes"    : min_gap,
        })

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    # Flag anomalously high velocity (> mean + 2*std)
    mean_v = result["Avg_Txns_per_Day"].mean()
    std_v  = result["Avg_Txns_per_Day"].std()
    result["Velocity_Anomaly"] = result["Avg_Txns_per_Day"] > (mean_v + 2 * std_v)
    return result.sort_values("Avg_Txns_per_Day", ascending=False)
