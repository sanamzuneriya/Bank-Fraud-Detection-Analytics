"""
data_cleaning.py — Pandas/NumPy-based data quality and cleaning pipeline.
Includes MOD-01 (Benford's Law), MOD-02 (skewness/kurtosis), MOD-03 (round-number bias).
"""

import pandas as pd
import numpy as np


def run_cleaning_pipeline(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Execute the full cleaning pipeline.
    Returns (cleaned_df, quality_report).
    """
    report = {}
    original_shape = df.shape
    df = df.copy()

    # ── 1. Missing values ────────────────────────────────────────────────────
    missing_before = df.isnull().sum().sum()
    report["missing_before"] = int(missing_before)

    for col in ["Transaction_Amount", "Recovered_Amount", "Account_Balance"]:
        if col in df.columns:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    for col in ["Merchant_Name", "PIN_Code", "Transaction_Type", "Area", "City", "State"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    for col in ["Fraud_Status"]:
        if col in df.columns:
            df[col] = df[col].fillna("Genuine")

    for col in ["Fraud_Reason"]:
        if col in df.columns:
            df[col] = df[col].fillna("")

    missing_after = df.isnull().sum().sum()
    report["missing_after"] = int(missing_after)
    report["missing_fixed"] = int(missing_before - missing_after)

    # ── 2. Duplicates ────────────────────────────────────────────────────────
    dup_count = df.duplicated(subset=["Transaction_ID"]).sum()
    report["duplicates_removed"] = int(dup_count)
    df = df.drop_duplicates(subset=["Transaction_ID"], keep="first")

    # ── 3. Negative amounts ──────────────────────────────────────────────────
    if "Transaction_Amount" in df.columns:
        neg_mask = df["Transaction_Amount"] < 0
        report["negative_amounts"] = int(neg_mask.sum())
        df.loc[neg_mask, "Transaction_Amount"] = df.loc[neg_mask, "Transaction_Amount"].abs()

    # ── 4. Date/time coercion ────────────────────────────────────────────────
    if "Transaction_Date" in df.columns:
        before_dt = df["Transaction_Date"].isnull().sum()
        df["Transaction_Date"] = pd.to_datetime(df["Transaction_Date"], errors="coerce")
        after_dt  = df["Transaction_Date"].isnull().sum()
        report["invalid_dates"] = int(after_dt - before_dt) if after_dt > before_dt else 0
        df = df.dropna(subset=["Transaction_Date"])

    # ── 5. Outlier identification (IQR) ──────────────────────────────────────
    if "Transaction_Amount" in df.columns:
        Q1 = df["Transaction_Amount"].quantile(0.25)
        Q3 = df["Transaction_Amount"].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 3 * IQR
        upper = Q3 + 3 * IQR
        outlier_mask = (df["Transaction_Amount"] < lower) | (df["Transaction_Amount"] > upper)
        report["outliers_detected"]    = int(outlier_mask.sum())
        report["outlier_lower_bound"]  = round(float(lower), 2)
        report["outlier_upper_bound"]  = round(float(upper), 2)
        df["Amount_Outlier_Flag"]      = outlier_mask.astype(int)

    # ── 6. Invalid status values ─────────────────────────────────────────────
    valid_fraud   = {"Genuine", "Fraud", "Suspicious"}
    valid_status  = {"Success", "Failed", "Pending"}
    if "Fraud_Status" in df.columns:
        inv_fraud = ~df["Fraud_Status"].isin(valid_fraud)
        report["invalid_fraud_status"] = int(inv_fraud.sum())
        df.loc[inv_fraud, "Fraud_Status"] = "Genuine"
    if "Transaction_Status" in df.columns:
        inv_status = ~df["Transaction_Status"].isin(valid_status)
        report["invalid_txn_status"] = int(inv_status.sum())
        df.loc[inv_status, "Transaction_Status"] = "Success"

    # ── 7. Data consistency — Recovered_Amount > Transaction_Amount ──────────
    if "Recovered_Amount" in df.columns and "Transaction_Amount" in df.columns:
        inconsistent = df["Recovered_Amount"] > df["Transaction_Amount"]
        report["recovery_inconsistencies"] = int(inconsistent.sum())
        df.loc[inconsistent, "Recovered_Amount"] = df.loc[inconsistent, "Transaction_Amount"]

    # ── 8. Derived helper columns ────────────────────────────────────────────
    if "Transaction_Date" in df.columns:
        df["Year"]         = df["Transaction_Date"].dt.year
        df["Month"]        = df["Transaction_Date"].dt.month
        df["Month_Name"]   = df["Transaction_Date"].dt.strftime("%b %Y")
        df["Day_of_Week"]  = df["Transaction_Date"].dt.day_name()
        df["Week_Number"]  = df["Transaction_Date"].dt.isocalendar().week.astype(int)
        df["Quarter"]      = df["Transaction_Date"].dt.quarter
        df["Day_of_Month"] = df["Transaction_Date"].dt.day

    if "Transaction_Time" in df.columns:
        df["Hour"] = df["Transaction_Time"].str[:2].str.extract(r"(\d+)")[0]
        df["Hour"] = pd.to_numeric(df["Hour"], errors="coerce").fillna(0).astype(int)
        df["Time_Period"] = df["Hour"].apply(_time_period)

    # ── MOD-02: Distribution shape statistics ────────────────────────────────
    if "Transaction_Amount" in df.columns:
        amt = df["Transaction_Amount"].dropna()
        report["amount_skewness"] = round(float(amt.skew()), 4)
        report["amount_kurtosis"] = round(float(amt.kurtosis()), 4)
        report["amount_mean"]     = round(float(amt.mean()), 2)
        report["amount_std"]      = round(float(amt.std()), 2)
        report["amount_cv"]       = round(float(amt.std() / amt.mean() * 100), 2) if amt.mean() > 0 else 0.0

    report["original_rows"]  = original_shape[0]
    report["cleaned_rows"]   = len(df)
    report["rows_removed"]   = original_shape[0] - len(df)
    report["original_cols"]  = original_shape[1]
    report["cleaned_cols"]   = df.shape[1]
    return df, report


def _time_period(hour: int) -> str:
    if 0 <= hour < 6:
        return "Late Night (0-6)"
    elif 6 <= hour < 12:
        return "Morning (6-12)"
    elif 12 <= hour < 18:
        return "Afternoon (12-18)"
    else:
        return "Evening/Night (18-24)"


def get_quality_score(report: dict) -> float:
    """Return a 0-100 data quality score."""
    issues = (
        report.get("missing_before", 0)
        + report.get("duplicates_removed", 0)
        + report.get("negative_amounts", 0)
        + report.get("invalid_dates", 0)
        + report.get("invalid_fraud_status", 0)
        + report.get("recovery_inconsistencies", 0)
    )
    total = max(report.get("original_rows", 1), 1)
    score = max(0.0, 100.0 - (issues / total * 100))
    return round(score, 1)


# ── MOD-01: Benford's Law Analysis ───────────────────────────────────────────

def benford_analysis(df: pd.DataFrame) -> dict:
    """
    MOD-01: Apply Benford's Law to Transaction_Amount.
    Returns per-digit expected/observed % and an MAD conformance score.
    P(d) = log10(1 + 1/d)
    """
    if "Transaction_Amount" not in df.columns:
        return {"table": pd.DataFrame(), "MAD": 0.0, "Conformance": "N/A"}

    expected = {d: np.log10(1 + 1 / d) * 100 for d in range(1, 10)}
    amounts  = df["Transaction_Amount"].dropna()
    amounts  = amounts[amounts > 0]

    def _first_digit(x):
        s = str(int(abs(x))).lstrip("0")
        return int(s[0]) if s else None

    first_digits = amounts.apply(_first_digit).dropna().astype(int)
    first_digits = first_digits[first_digits.between(1, 9)]

    observed = first_digits.value_counts(normalize=True).sort_index() * 100

    rows = []
    for d in range(1, 10):
        exp = round(expected[d], 2)
        obs = round(float(observed.get(d, 0)), 2)
        rows.append({
            "Digit"       : d,
            "Expected_%"  : exp,
            "Observed_%"  : obs,
            "Deviation"   : round(abs(obs - exp), 2),
        })
    result_df = pd.DataFrame(rows)
    mad = round(float(result_df["Deviation"].mean()), 4)

    if mad < 0.6:
        conformance = "Close Conformance"
    elif mad < 1.2:
        conformance = "Acceptable"
    elif mad < 1.5:
        conformance = "Marginal"
    else:
        conformance = "Nonconformance"

    return {
        "table"       : result_df,
        "MAD"         : mad,
        "Conformance" : conformance,
        "total_amounts": len(first_digits),
    }


# ── MOD-03: Round-Number Bias Detection ──────────────────────────────────────

def round_number_analysis(df: pd.DataFrame) -> dict:
    """
    MOD-03: Identify transactions with suspiciously round amounts.
    Elevated rate of round numbers (>35%) may indicate fabricated transactions.
    """
    if "Transaction_Amount" not in df.columns:
        return {}

    amt = df["Transaction_Amount"].dropna()
    total = len(amt)
    if total == 0:
        return {}

    round_1k   = int((amt % 1000  == 0).sum())
    round_500  = int((amt % 500   == 0).sum())
    round_10k  = int((amt % 10000 == 0).sum())
    exact_rupee= int((amt % 1     == 0).sum())

    # Combined: any round amount (divisible by 500)
    round_any  = int((amt % 500 == 0).sum())
    round_rate = round(round_any / total * 100, 2)

    baseline_rate = 15.0  # expected % of genuine transactions

    return {
        "total_transactions"  : total,
        "round_1k_count"      : round_1k,
        "round_500_count"     : round_500,
        "round_10k_count"     : round_10k,
        "exact_rupee_count"   : exact_rupee,
        "round_any_count"     : round_any,
        "round_rate_%"        : round_rate,
        "baseline_rate_%"     : baseline_rate,
        "elevated"            : round_rate > 35.0,
        "assessment"          : (
            "Elevated round-number rate — possible amount fabrication"
            if round_rate > 35.0
            else "Within normal range"
        ),
    }
