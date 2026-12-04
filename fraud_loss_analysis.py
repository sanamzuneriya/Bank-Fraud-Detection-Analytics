"""
fraud_loss_analysis.py — financial impact calculations.
Includes MOD-11 (Pareto), MOD-12 (MoM growth), MOD-13 (loss-volume ratio).
"""

import pandas as pd
import numpy as np


def _get_fraud(df: pd.DataFrame) -> pd.DataFrame:
    if "Detection_Category" in df.columns:
        return df[df["Detection_Category"] == "Confirmed Fraud"]
    return df[df.get("Fraud_Status", pd.Series()) == "Fraud"]


def compute_loss_metrics(df: pd.DataFrame) -> dict:
    fraud_df  = _get_fraud(df)
    gross_loss = float(fraud_df["Transaction_Amount"].sum())
    recovered  = float(fraud_df["Recovered_Amount"].sum()) if "Recovered_Amount" in fraud_df.columns else 0.0
    net_loss   = gross_loss - recovered
    fraud_count= len(fraud_df)
    total_txns = len(df)
    total_vol  = float(df["Transaction_Amount"].sum())

    recovery_pct   = round(recovered / gross_loss * 100, 2) if gross_loss > 0 else 0.0
    fraud_loss_pct = round(gross_loss / total_vol  * 100, 2) if total_vol  > 0 else 0.0
    avg_fraud = round(float(fraud_df["Transaction_Amount"].mean()), 2) if fraud_count > 0 else 0.0
    max_fraud = round(float(fraud_df["Transaction_Amount"].max()),  2) if fraud_count > 0 else 0.0
    min_fraud = round(float(fraud_df["Transaction_Amount"].min()),  2) if fraud_count > 0 else 0.0

    return {
        "confirmed_fraud_cases" : fraud_count,
        "total_transactions"    : total_txns,
        "gross_fraud_loss"      : round(gross_loss, 2),
        "total_recovered"       : round(recovered,  2),
        "net_financial_loss"    : round(net_loss,   2),
        "unrecovered_amount"    : round(net_loss,   2),
        "recovery_percentage"   : recovery_pct,
        "fraud_loss_percentage" : fraud_loss_pct,
        "avg_fraud_amount"      : avg_fraud,
        "max_fraud_amount"      : max_fraud,
        "min_fraud_amount"      : min_fraud,
        "total_transaction_vol" : round(total_vol, 2),
    }


def daily_loss(df: pd.DataFrame) -> pd.DataFrame:
    if "Transaction_Date" not in df.columns:
        return pd.DataFrame()
    fraud_df = _get_fraud(df)
    if fraud_df.empty:
        return pd.DataFrame()
    result = fraud_df.groupby(fraud_df["Transaction_Date"].dt.date).agg(
        Fraud_Cases  = ("Transaction_ID", "count"),
        Fraud_Amount = ("Transaction_Amount", "sum"),
        Recovered    = ("Recovered_Amount", "sum"),
    ).reset_index()
    result.columns = ["Date", "Fraud_Cases", "Fraud_Amount", "Recovered"]
    result["Net_Loss"] = result["Fraud_Amount"] - result["Recovered"]
    return result.sort_values("Date")


def monthly_loss(df: pd.DataFrame) -> pd.DataFrame:
    if "Transaction_Date" not in df.columns:
        return pd.DataFrame()
    fraud_df = _get_fraud(df)
    if fraud_df.empty:
        return pd.DataFrame()
    fraud_df = fraud_df.copy()
    fraud_df["YearMonth"] = fraud_df["Transaction_Date"].dt.to_period("M")
    result = fraud_df.groupby("YearMonth").agg(
        Fraud_Cases  = ("Transaction_ID", "count"),
        Fraud_Amount = ("Transaction_Amount", "sum"),
        Recovered    = ("Recovered_Amount", "sum"),
    ).reset_index()
    result.columns = ["YearMonth", "Fraud_Cases", "Fraud_Amount", "Recovered"]
    result["YearMonth"] = result["YearMonth"].astype(str)
    result["Net_Loss"]  = result["Fraud_Amount"] - result["Recovered"]
    result = result.sort_values("YearMonth")
    # MOD-12: Month-over-Month growth columns
    result["MoM_Cases_%"]  = result["Fraud_Cases"].pct_change().mul(100).round(2)
    result["MoM_Amount_%"] = result["Fraud_Amount"].pct_change().mul(100).round(2)
    result["MoM_Recovery_%"] = result["Recovered"].pct_change().mul(100).round(2)
    return result


def yearly_loss(df: pd.DataFrame) -> pd.DataFrame:
    if "Transaction_Date" not in df.columns:
        return pd.DataFrame()
    fraud_df = _get_fraud(df)
    if fraud_df.empty:
        return pd.DataFrame()
    fraud_df = fraud_df.copy()
    fraud_df["Year"] = fraud_df["Transaction_Date"].dt.year
    result = fraud_df.groupby("Year").agg(
        Fraud_Cases  = ("Transaction_ID", "count"),
        Fraud_Amount = ("Transaction_Amount", "sum"),
        Recovered    = ("Recovered_Amount", "sum"),
    ).reset_index()
    result["Net_Loss"]     = result["Fraud_Amount"] - result["Recovered"]
    result["YoY_Cases_%"]  = result["Fraud_Cases"].pct_change().mul(100).round(2)
    result["YoY_Amount_%"] = result["Fraud_Amount"].pct_change().mul(100).round(2)
    return result


def weekly_loss(df: pd.DataFrame) -> pd.DataFrame:
    if "Transaction_Date" not in df.columns:
        return pd.DataFrame()
    fraud_df = _get_fraud(df)
    if fraud_df.empty:
        return pd.DataFrame()
    fraud_df = fraud_df.copy()
    fraud_df["Year_Week"] = fraud_df["Transaction_Date"].dt.strftime("W%V-%Y")
    result = fraud_df.groupby("Year_Week").agg(
        Fraud_Cases  = ("Transaction_ID", "count"),
        Fraud_Amount = ("Transaction_Amount", "sum"),
        Recovered    = ("Recovered_Amount", "sum"),
    ).reset_index()
    result["Net_Loss"] = result["Fraud_Amount"] - result["Recovered"]
    return result


def recovery_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    if "Recovery_Status" not in df.columns:
        return pd.DataFrame()
    fraud_df = _get_fraud(df)
    if fraud_df.empty:
        return pd.DataFrame()
    result = fraud_df.groupby("Recovery_Status").agg(
        Count        = ("Transaction_ID", "count"),
        Total_Amount = ("Transaction_Amount", "sum"),
        Recovered    = ("Recovered_Amount", "sum"),
    ).reset_index()
    return result


# ── MOD-11: Pareto / 80-20 Loss Concentration Analysis ───────────────────────

def pareto_analysis(df: pd.DataFrame) -> dict:
    """
    MOD-11: Identify what % of fraud cases cause 80% of the total financial loss.
    Returns concentration metrics and a cumulative sorted DataFrame.
    """
    fraud_df = _get_fraud(df)
    if fraud_df.empty:
        return {"cases_for_80pct_loss": 0, "top_20pct_loss_pct": 0.0, "pareto_df": pd.DataFrame()}

    sorted_df = fraud_df[["Transaction_ID", "Transaction_Amount", "Customer_ID", "City", "State"]].copy()
    sorted_df = sorted_df.sort_values("Transaction_Amount", ascending=False).reset_index(drop=True)

    total_loss   = sorted_df["Transaction_Amount"].sum()
    sorted_df["Cumulative_Loss"]    = sorted_df["Transaction_Amount"].cumsum()
    sorted_df["Cumulative_Loss_%"]  = (sorted_df["Cumulative_Loss"] / total_loss * 100).round(2)
    sorted_df["Transaction_Rank"]   = range(1, len(sorted_df) + 1)
    sorted_df["Transaction_Rank_%"] = (sorted_df["Transaction_Rank"] / len(sorted_df) * 100).round(2)

    # Transactions needed to cover 80% of total loss
    cases_for_80 = int((sorted_df["Cumulative_Loss_%"] <= 80).sum()) + 1
    cases_for_80 = min(cases_for_80, len(sorted_df))

    # Top 20% of cases — what % of total loss do they represent?
    top_20_cutoff = max(1, int(len(sorted_df) * 0.20))
    top_20_loss   = float(sorted_df.head(top_20_cutoff)["Transaction_Amount"].sum())
    top_20_pct    = round(top_20_loss / total_loss * 100, 2) if total_loss > 0 else 0.0

    return {
        "total_fraud_cases"    : len(sorted_df),
        "total_fraud_loss"     : round(total_loss, 2),
        "cases_for_80pct_loss" : cases_for_80,
        "pct_cases_for_80pct"  : round(cases_for_80 / len(sorted_df) * 100, 2),
        "top_20pct_cases"      : top_20_cutoff,
        "top_20pct_loss"       : round(top_20_loss, 2),
        "top_20pct_loss_pct"   : top_20_pct,
        "pareto_df"            : sorted_df,
    }


# ── MOD-13: Loss-to-Volume Ratio Trending ────────────────────────────────────

def loss_volume_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """
    MOD-13: Monthly ratio of fraud amount to total transaction volume.
    Increasing ratio -> fraud growing faster than legitimate business.
    """
    if "Transaction_Date" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    df["YearMonth"] = df["Transaction_Date"].dt.to_period("M")
    fraud_df = _get_fraud(df)

    all_vol = df.groupby("YearMonth")["Transaction_Amount"].sum().rename("Total_Volume")
    if fraud_df.empty:
        return pd.DataFrame()
    fraud_vol = fraud_df.groupby(fraud_df["Transaction_Date"].dt.to_period("M"))["Transaction_Amount"].sum().rename("Fraud_Amount")

    result = pd.concat([all_vol, fraud_vol], axis=1).fillna(0).reset_index()
    result.columns = ["YearMonth", "Total_Volume", "Fraud_Amount"]
    result["YearMonth"]          = result["YearMonth"].astype(str)
    result["Loss_Volume_Ratio_%"] = (result["Fraud_Amount"] / result["Total_Volume"].replace(0, np.nan) * 100).round(4).fillna(0)
    result["Ratio_MoM_Change"]   = result["Loss_Volume_Ratio_%"].diff().round(4)
    return result.sort_values("YearMonth")
