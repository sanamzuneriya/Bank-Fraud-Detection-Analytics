"""
statistical_analysis.py — Advanced statistical analysis module (new).
MOD-28 functions: descriptive_stats_full, z_score_analysis, correlation_analysis,
                  seasonality_index, percentile_bands.
"""

import pandas as pd
import numpy as np


def descriptive_stats_full(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extended descriptive statistics for Transaction_Amount including
    skewness, kurtosis, CV, and multiple percentiles.
    """
    if "Transaction_Amount" not in df.columns:
        return pd.DataFrame()
    amt = df["Transaction_Amount"].dropna()
    if len(amt) == 0:
        return pd.DataFrame()

    pcts = [5, 10, 25, 50, 75, 90, 95, 99]
    pct_vals = {f"P{p}": round(float(amt.quantile(p / 100)), 2) for p in pcts}

    stats = {
        "Count"               : int(len(amt)),
        "Mean"                : round(float(amt.mean()), 2),
        "Median (P50)"        : round(float(amt.median()), 2),
        "Mode"                : round(float(amt.mode().iloc[0]) if not amt.mode().empty else 0, 2),
        "Std Dev"             : round(float(amt.std()), 2),
        "Variance"            : round(float(amt.var()), 2),
        "Min"                 : round(float(amt.min()), 2),
        "Max"                 : round(float(amt.max()), 2),
        "Range"               : round(float(amt.max() - amt.min()), 2),
        "IQR (Q3-Q1)"         : round(float(amt.quantile(0.75) - amt.quantile(0.25)), 2),
        "CV (%)"              : round(float(amt.std() / amt.mean() * 100), 2) if amt.mean() > 0 else 0.0,
        "Skewness"            : round(float(amt.skew()), 4),
        "Kurtosis (excess)"   : round(float(amt.kurtosis()), 4),
        **pct_vals,
    }
    result = pd.DataFrame(list(stats.items()), columns=["Statistic", "Value"])
    return result


def z_score_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute global Z-score for each transaction's amount relative to the full dataset.
    Adds: Global_Z_Score, Global_Z_Band (Normal/Moderate/High/Extreme)
    """
    if "Transaction_Amount" not in df.columns:
        return df
    df = df.copy()
    mean = df["Transaction_Amount"].mean()
    std  = df["Transaction_Amount"].std()
    if std == 0:
        df["Global_Z_Score"] = 0.0
        df["Global_Z_Band"]  = "Normal"
        return df
    df["Global_Z_Score"] = ((df["Transaction_Amount"] - mean) / std).round(4)
    df["Global_Z_Band"]  = pd.cut(
        df["Global_Z_Score"].abs(),
        bins=[0, 1, 2, 3, np.inf],
        labels=["Normal", "Moderate", "High", "Extreme"]
    ).astype(str)
    return df


def z_score_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return count and total amount per Z-score band."""
    if "Global_Z_Band" not in df.columns:
        df = z_score_analysis(df)
    result = df.groupby("Global_Z_Band").agg(
        Count        = ("Transaction_ID", "count"),
        Total_Amount = ("Transaction_Amount", "sum"),
        Avg_Amount   = ("Transaction_Amount", "mean"),
    ).reset_index()
    result["Total_Amount"] = result["Total_Amount"].round(2)
    result["Avg_Amount"]   = result["Avg_Amount"].round(2)
    return result


def correlation_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pearson correlation matrix between numeric columns:
    Transaction_Amount, Account_Balance, Recovered_Amount, Hour.
    """
    numeric_cols = ["Transaction_Amount", "Account_Balance", "Recovered_Amount", "Hour"]
    available    = [c for c in numeric_cols if c in df.columns]
    if len(available) < 2:
        return pd.DataFrame()
    return df[available].corr(method="pearson").round(4)


def seasonality_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute fraud seasonality index per calendar month (1-12).
    Index > 1.0 -> above-average fraud month.
    Index < 1.0 -> below-average fraud month.
    """
    if "Transaction_Date" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    df["Month_Num"] = pd.to_datetime(df["Transaction_Date"]).dt.month
    has_cat   = "Detection_Category" in df.columns
    fraud_df  = df[df["Detection_Category"] == "Confirmed Fraud"] if has_cat else df[df["Fraud_Status"] == "Fraud"]
    if fraud_df.empty:
        return pd.DataFrame()

    # Count distinct years in data for normalising
    years_in_data = df["Transaction_Date"].dt.year.nunique()
    years_in_data = max(years_in_data, 1)

    monthly = fraud_df.groupby("Month_Num")["Transaction_ID"].count().reset_index()
    monthly.columns = ["Month_Num", "Fraud_Cases"]

    # Average monthly fraud across all months
    total_fraud_months = max(len(fraud_df.groupby(
        [df["Transaction_Date"].dt.year, df["Transaction_Date"].dt.month]
    )), 1)
    overall_avg = float(fraud_df["Transaction_ID"].count()) / total_fraud_months

    monthly["Seasonality_Index"] = (monthly["Fraud_Cases"] / overall_avg).round(3)
    month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                   7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
    monthly["Month_Name"] = monthly["Month_Num"].map(month_names)
    monthly["Interpretation"] = monthly["Seasonality_Index"].apply(
        lambda x: "High Fraud Month" if x > 1.2 else ("Low Fraud Month" if x < 0.8 else "Average")
    )
    return monthly.sort_values("Month_Num")


def percentile_bands(df: pd.DataFrame) -> pd.DataFrame:
    """
    Classify each transaction into percentile bands based on amount.
    Adds: Amount_Percentile_Band column.
    """
    if "Transaction_Amount" not in df.columns:
        return df
    df = df.copy()
    pcts = df["Transaction_Amount"].quantile([0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    df["Amount_Percentile_Band"] = pd.cut(
        df["Transaction_Amount"],
        bins=[-np.inf, pcts[0.25], pcts[0.50], pcts[0.75],
              pcts[0.90], pcts[0.95], pcts[0.99], np.inf],
        labels=["Bottom 25%", "25-50%", "50-75%", "75-90%", "90-95%", "95-99%", "Top 1%"]
    ).astype(str)
    return df


def percentile_band_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return fraud rate per percentile band."""
    if "Amount_Percentile_Band" not in df.columns:
        df = percentile_bands(df)
    has_cat  = "Detection_Category" in df.columns
    fraud_df = df[df["Detection_Category"] == "Confirmed Fraud"] if has_cat else df[df["Fraud_Status"] == "Fraud"]

    total = df.groupby("Amount_Percentile_Band")["Transaction_ID"].count().rename("Total_Txns")
    fraud = fraud_df.groupby("Amount_Percentile_Band")["Transaction_ID"].count().rename("Fraud_Txns")
    result = pd.concat([total, fraud], axis=1).fillna(0).reset_index()
    result.columns = ["Amount_Band", "Total_Txns", "Fraud_Txns"]
    result["Fraud_Rate_%"] = (result["Fraud_Txns"] / result["Total_Txns"] * 100).round(2)
    return result
