"""
transaction_analytics.py — channel, volume and temporal analytics.
Includes MOD-07 (QoQ/YoY), MOD-08 (moving averages), MOD-09 (burst detection), MOD-10 (CV).
"""

import pandas as pd
import numpy as np


def channel_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "Transaction_Type" not in df.columns:
        return pd.DataFrame()
    fraud_df = df[df["Detection_Category"] == "Confirmed Fraud"] if "Detection_Category" in df.columns else df[df["Fraud_Status"] == "Fraud"]
    vol = df.groupby("Transaction_Type").agg(
        Total_Transactions = ("Transaction_ID", "count"),
        Total_Amount       = ("Transaction_Amount", "sum"),
        Avg_Amount         = ("Transaction_Amount", "mean"),
        Std_Amount         = ("Transaction_Amount", "std"),
    ).reset_index()
    frq = fraud_df.groupby("Transaction_Type").agg(
        Fraud_Count  = ("Transaction_ID", "count"),
        Fraud_Amount = ("Transaction_Amount", "sum"),
    ).reset_index()
    summary = vol.merge(frq, on="Transaction_Type", how="left").fillna(0)
    summary["Fraud_Count"]  = summary["Fraud_Count"].astype(int)
    summary["Fraud_Rate_%"] = (summary["Fraud_Count"] / summary["Total_Transactions"] * 100).round(2)
    # MOD-10: Coefficient of Variation per channel
    summary["CV_%"] = (summary["Std_Amount"] / summary["Avg_Amount"].replace(0, np.nan) * 100).round(2).fillna(0)
    summary = summary.sort_values("Fraud_Count", ascending=False)
    return summary


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    if "Transaction_Date" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    df["YearMonth"]  = df["Transaction_Date"].dt.to_period("M")
    fraud_mask       = df.get("Detection_Category", pd.Series(["Genuine"] * len(df))) == "Confirmed Fraud"
    monthly_all      = df.groupby("YearMonth").agg(
        Total_Txns   = ("Transaction_ID", "count"),
        Total_Amount = ("Transaction_Amount", "sum"),
    )
    monthly_fraud    = df[fraud_mask].groupby("YearMonth").agg(
        Fraud_Txns   = ("Transaction_ID", "count"),
        Fraud_Amount = ("Transaction_Amount", "sum"),
    )
    result = monthly_all.join(monthly_fraud, how="left").fillna(0).reset_index()
    result["YearMonth"] = result["YearMonth"].astype(str)
    return result.sort_values("YearMonth")


def daily_trend(df: pd.DataFrame) -> pd.DataFrame:
    if "Transaction_Date" not in df.columns:
        return pd.DataFrame()
    fraud_mask = df.get("Detection_Category", pd.Series(["Genuine"] * len(df))) == "Confirmed Fraud"
    daily_all  = df.groupby(df["Transaction_Date"].dt.date).agg(
        Total_Txns   = ("Transaction_ID", "count"),
        Total_Amount = ("Transaction_Amount", "sum"),
    )
    daily_fraud = df[fraud_mask].groupby(df["Transaction_Date"].dt.date).agg(
        Fraud_Txns   = ("Transaction_ID", "count"),
        Fraud_Amount = ("Transaction_Amount", "sum"),
    )
    result = daily_all.join(daily_fraud, how="left").fillna(0).reset_index()
    result.columns = ["Date", "Total_Txns", "Total_Amount", "Fraud_Txns", "Fraud_Amount"]
    result = result.sort_values("Date")
    # MOD-08: Moving averages
    result["MA7_Fraud_Amount"]  = result["Fraud_Amount"].rolling(window=7,  min_periods=1).mean().round(2)
    result["MA30_Fraud_Amount"] = result["Fraud_Amount"].rolling(window=30, min_periods=1).mean().round(2)
    result["MA7_Fraud_Txns"]    = result["Fraud_Txns"].rolling(window=7,  min_periods=1).mean().round(2)
    return result


def status_summary(df: pd.DataFrame) -> dict:
    total      = len(df)
    success    = int((df["Transaction_Status"] == "Success").sum()) if "Transaction_Status" in df.columns else 0
    failed     = int((df["Transaction_Status"] == "Failed").sum())  if "Transaction_Status" in df.columns else 0
    confirmed  = int((df.get("Detection_Category", pd.Series()) == "Confirmed Fraud").sum())
    suspicious = int((df.get("Detection_Category", pd.Series()) == "Suspicious").sum())
    return {
        "total"               : total,
        "success"             : success,
        "failed"              : failed,
        "confirmed_fraud"     : confirmed,
        "suspicious"          : suspicious,
        "genuine"             : total - confirmed - suspicious,
        "success_pct"         : round(success / max(total, 1) * 100, 2),
        "failed_pct"          : round(failed  / max(total, 1) * 100, 2),
        "fraud_pct"           : round(confirmed / max(total, 1) * 100, 2),
    }


def _ensure_hour(df: pd.DataFrame) -> pd.Series:
    if "Hour" in df.columns:
        return pd.to_numeric(df["Hour"], errors="coerce").fillna(0).astype(int)
    if "Transaction_Time" in df.columns:
        return (
            df["Transaction_Time"].astype(str).str[:2]
            .str.extract(r"(\d+)")[0]
            .pipe(pd.to_numeric, errors="coerce")
            .fillna(0).astype(int)
        )
    if "Transaction_Date" in df.columns:
        dt = pd.to_datetime(df["Transaction_Date"], errors="coerce")
        return dt.dt.hour.fillna(0).astype(int)
    return pd.Series([0] * len(df), dtype=int)


def _ensure_day_of_week(df: pd.DataFrame) -> pd.Series:
    if "Day_of_Week" in df.columns:
        return df["Day_of_Week"].astype(str)
    if "Transaction_Date" in df.columns:
        dt = pd.to_datetime(df["Transaction_Date"], errors="coerce")
        return dt.dt.day_name().fillna("Unknown")
    return pd.Series(["Unknown"] * len(df), dtype=str)


def hourly_distribution(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    df = df.copy()
    df["_hour"]    = _ensure_hour(df)
    fraud_mask     = df.get("Detection_Category", pd.Series(["Genuine"] * len(df))) == "Confirmed Fraud"
    hourly_all     = df.groupby("_hour")["Transaction_ID"].count().rename("Total_Txns")
    hourly_fraud   = df[fraud_mask].groupby("_hour")["Transaction_ID"].count().rename("Fraud_Txns")
    result = pd.concat([hourly_all, hourly_fraud], axis=1).fillna(0).reset_index()
    result = result.rename(columns={"_hour": "Hour"})
    result["Fraud_Txns"] = result["Fraud_Txns"].astype(int)
    return result.sort_values("Hour")


def weekday_distribution(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    df = df.copy()
    df["_dow"] = _ensure_day_of_week(df)
    order      = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    fraud_mask = df.get("Detection_Category", pd.Series(["Genuine"] * len(df))) == "Confirmed Fraud"
    week_all   = df.groupby("_dow")["Transaction_ID"].count().rename("Total_Txns")
    week_fraud = df[fraud_mask].groupby("_dow")["Transaction_ID"].count().rename("Fraud_Txns")
    result     = pd.concat([week_all, week_fraud], axis=1).fillna(0).reset_index()
    result     = result.rename(columns={"_dow": "Day_of_Week"})
    result["Fraud_Txns"]  = result["Fraud_Txns"].astype(int)
    result["Day_of_Week"] = pd.Categorical(result["Day_of_Week"], categories=order, ordered=True)
    return result.sort_values("Day_of_Week")


def amount_statistics(df: pd.DataFrame) -> dict:
    amt = df["Transaction_Amount"].dropna()
    if len(amt) == 0:
        return {k: 0.0 for k in ["mean","median","std","min","max","q1","q3","iqr","skewness","kurtosis","cv"]}
    return {
        "mean"     : round(float(amt.mean()),   2),
        "median"   : round(float(amt.median()), 2),
        "std"      : round(float(amt.std()),    2),
        "min"      : round(float(amt.min()),    2),
        "max"      : round(float(amt.max()),    2),
        "q1"       : round(float(amt.quantile(0.25)), 2),
        "q3"       : round(float(amt.quantile(0.75)), 2),
        "iqr"      : round(float(amt.quantile(0.75) - amt.quantile(0.25)), 2),
        "skewness" : round(float(amt.skew()), 4),
        "kurtosis" : round(float(amt.kurtosis()), 4),
        "cv"       : round(float(amt.std() / amt.mean() * 100), 2) if amt.mean() > 0 else 0.0,
    }


# ── MOD-07: Quarterly trend and QoQ growth ───────────────────────────────────

def quarterly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """MOD-07: Returns quarterly fraud metrics with QoQ growth %."""
    if "Transaction_Date" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    df["YearQ"] = df["Transaction_Date"].dt.to_period("Q").astype(str)
    fraud_mask  = df.get("Detection_Category", pd.Series(["Genuine"] * len(df))) == "Confirmed Fraud"

    all_q   = df.groupby("YearQ").agg(
        Total_Txns   = ("Transaction_ID", "count"),
        Total_Amount = ("Transaction_Amount", "sum"),
    )
    fraud_q = df[fraud_mask].groupby("YearQ").agg(
        Fraud_Cases  = ("Transaction_ID", "count"),
        Fraud_Amount = ("Transaction_Amount", "sum"),
        Recovered    = ("Recovered_Amount", "sum"),
    )
    result = all_q.join(fraud_q, how="left").fillna(0).reset_index()
    result = result.sort_values("YearQ")
    result["Fraud_Cases"]     = result["Fraud_Cases"].astype(int)
    result["Net_Loss"]        = result["Fraud_Amount"] - result["Recovered"]
    result["QoQ_Cases_%"]     = result["Fraud_Cases"].pct_change().mul(100).round(2)
    result["QoQ_Amount_%"]    = result["Fraud_Amount"].pct_change().mul(100).round(2)
    return result


def yoy_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """MOD-07: Side-by-side year-over-year comparison."""
    if "Transaction_Date" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    df["Year"] = df["Transaction_Date"].dt.year
    fraud_mask = df.get("Detection_Category", pd.Series(["Genuine"] * len(df))) == "Confirmed Fraud"
    all_y   = df.groupby("Year").agg(
        Total_Txns   = ("Transaction_ID", "count"),
        Total_Amount = ("Transaction_Amount", "sum"),
    )
    fraud_y = df[fraud_mask].groupby("Year").agg(
        Fraud_Cases  = ("Transaction_ID", "count"),
        Fraud_Amount = ("Transaction_Amount", "sum"),
        Recovered    = ("Recovered_Amount", "sum"),
    )
    result = all_y.join(fraud_y, how="left").fillna(0).reset_index()
    result["Net_Loss"]     = result["Fraud_Amount"] - result["Recovered"]
    result["YoY_Cases_%"]  = result["Fraud_Cases"].pct_change().mul(100).round(2)
    result["YoY_Amount_%"] = result["Fraud_Amount"].pct_change().mul(100).round(2)
    return result


# ── MOD-09: Intra-day fraud burst detection ───────────────────────────────────

def intraday_burst_analysis(df: pd.DataFrame, slot_minutes: int = 30) -> pd.DataFrame:
    """
    MOD-09: Identify 30-minute slots with statistically elevated fraud rates.
    Returns slots where fraud_rate Z-score > 2.0.
    """
    if "Transaction_Date" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    df["_hour"]     = _ensure_hour(df)
    df["_slot"]     = (df["_hour"] * 60 // slot_minutes)
    fraud_mask      = df.get("Detection_Category", pd.Series(["Genuine"] * len(df))) == "Confirmed Fraud"

    slot_all   = df.groupby("_slot")["Transaction_ID"].count().rename("Total_Txns")
    slot_fraud = df[fraud_mask].groupby("_slot")["Transaction_ID"].count().rename("Fraud_Txns")
    result     = pd.concat([slot_all, slot_fraud], axis=1).fillna(0).reset_index()
    result["Fraud_Txns"]  = result["Fraud_Txns"].astype(int)
    result["Fraud_Rate"]  = result["Fraud_Txns"] / result["Total_Txns"].replace(0, np.nan)

    mean_rate = result["Fraud_Rate"].mean()
    std_rate  = result["Fraud_Rate"].std()
    std_rate_safe = std_rate if std_rate != 0 else np.nan
    result["Z_Score"] = ((result["Fraud_Rate"] - mean_rate) / std_rate_safe).round(3)

    # Convert slot index to time label
    result["Slot_Start"] = result["_slot"].apply(
        lambda s: f"{(s * slot_minutes) // 60:02d}:{(s * slot_minutes) % 60:02d}"
    )
    result["Slot_End"]   = result["_slot"].apply(
        lambda s: f"{((s+1)*slot_minutes) // 60:02d}:{((s+1)*slot_minutes) % 60:02d}"
    )
    result["Elevated"]   = result["Z_Score"] > 2.0
    return result[["Slot_Start", "Slot_End", "Total_Txns", "Fraud_Txns", "Fraud_Rate", "Z_Score", "Elevated"]].sort_values("Z_Score", ascending=False)
