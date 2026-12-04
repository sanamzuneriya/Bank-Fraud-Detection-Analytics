"""
fraud_detection.py — Rule-based fraud detection engine (no ML).
Includes MOD-04 (rule co-occurrence), MOD-05 (composite risk score), MOD-06 (channel-shift rule).

IMPORTANT CLASSIFICATION PRINCIPLE
  "Confirmed Fraud"  -> Fraud_Status == "Fraud"  (dataset label / investigation result)
  "Suspicious"       -> Rule triggered BUT Fraud_Status != "Fraud"
  "Genuine"          -> No rule triggered AND Fraud_Status == "Genuine"
  A rule flag alone NEVER promotes a transaction to Confirmed Fraud.
"""

import pandas as pd
import numpy as np
from datetime import timedelta

DEFAULT_CONFIG = {
    "high_value_threshold"      : 200_000,
    "rapid_txn_window_minutes"  : 10,
    "rapid_txn_count"           : 3,
    "frequent_daily_count"      : 10,
    "failed_txn_window_minutes" : 30,
    "failed_txn_count"          : 3,
    "repeated_amount_window_hrs": 1,
    "repeated_amount_count"     : 3,
    "late_night_start_hr"       : 1,
    "late_night_end_hr"         : 5,
    "late_night_threshold"      : 50_000,
    "same_merchant_window_hrs"  : 2,
    "same_merchant_count"       : 4,
}

RISK_LEVELS = {
    "high_value"          : ("HIGH",   "HIGH-VALUE TRANSACTION DETECTED"),
    "rapid_transactions"  : ("HIGH",   "MULTIPLE RAPID TRANSACTIONS"),
    "failed_repeated"     : ("MEDIUM", "REPEATED FAILED TRANSACTIONS"),
    "unusual_frequency"   : ("MEDIUM", "UNUSUALLY FREQUENT TRANSACTIONS"),
    "repeated_amount"     : ("HIGH",   "IDENTICAL REPEATED AMOUNTS"),
    "late_night"          : ("MEDIUM", "UNUSUAL LATE-NIGHT TRANSACTION"),
    "exceeds_balance"     : ("HIGH",   "TRANSACTION EXCEEDS ACCOUNT BALANCE"),
    "shared_device"       : ("HIGH",   "MULTIPLE ACCOUNTS - SAME DEVICE"),
    "same_merchant"       : ("MEDIUM", "REPEATED SAME-MERCHANT TRANSACTIONS"),
    "amount_spike"        : ("MEDIUM", "SUDDEN AMOUNT VARIATION (OUTLIER)"),
    "geo_anomaly"         : ("HIGH",   "GEOGRAPHICAL LOCATION ANOMALY"),
    "atm_suspicious"      : ("MEDIUM", "SUSPICIOUS ATM WITHDRAWAL PATTERN"),
    "channel_shift"       : ("MEDIUM", "UNUSUAL CHANNEL SHIFT DETECTED"),   # MOD-06
}

# MOD-05: composite score weights
_RULE_WEIGHTS = {"HIGH": 15, "MEDIUM": 8}


def run_fraud_detection(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    df  = df.copy()

    for rule in RISK_LEVELS:
        df[f"flag_{rule}"] = False

    df["Detected_Rules"]    = ""
    df["Rule_Descriptions"] = ""
    df["Risk_Priority"]     = "LOW"

    df = _flag_high_value(df, cfg)
    df = _flag_rapid_transactions(df, cfg)
    df = _flag_failed_repeated(df, cfg)
    df = _flag_unusual_frequency(df, cfg)
    df = _flag_repeated_amounts(df, cfg)
    df = _flag_late_night(df, cfg)
    df = _flag_exceeds_balance(df, cfg)
    df = _flag_shared_device(df, cfg)
    df = _flag_same_merchant(df, cfg)
    df = _flag_amount_spike(df)
    df = _flag_atm_suspicious(df, cfg)
    df = _flag_channel_shift(df)       # MOD-06

    df = _aggregate_flags(df)
    df = _assign_final_category(df)
    df = _apply_composite_score(df)    # MOD-05
    return df


# ── Rule implementations ──────────────────────────────────────────────────────

def _flag_high_value(df, cfg):
    mask = df["Transaction_Amount"] >= cfg["high_value_threshold"]
    df.loc[mask, "flag_high_value"] = True
    return df


def _flag_rapid_transactions(df, cfg):
    if "Transaction_Date" not in df.columns:
        return df
    df_sorted = df.sort_values(["Customer_ID", "Transaction_Date"])
    window    = timedelta(minutes=cfg["rapid_txn_window_minutes"])
    flag_ids  = set()
    for cid, grp in df_sorted.groupby("Customer_ID"):
        dates = grp["Transaction_Date"].tolist()
        ids   = grp["Transaction_ID"].tolist()
        for i in range(len(dates)):
            count = sum(1 for j in range(len(dates))
                        if abs((dates[i] - dates[j]).total_seconds()) <= window.total_seconds())
            if count >= cfg["rapid_txn_count"]:
                flag_ids.add(ids[i])
    df.loc[df["Transaction_ID"].isin(flag_ids), "flag_rapid_transactions"] = True
    return df


def _flag_failed_repeated(df, cfg):
    if "Transaction_Status" not in df.columns:
        return df
    failed   = df[df["Transaction_Status"] == "Failed"].sort_values(["Customer_ID", "Transaction_Date"])
    window   = timedelta(minutes=cfg["failed_txn_window_minutes"])
    flag_ids = set()
    for cid, grp in failed.groupby("Customer_ID"):
        dates = grp["Transaction_Date"].tolist()
        ids   = grp["Transaction_ID"].tolist()
        for i in range(len(dates)):
            count = sum(1 for j in range(len(dates))
                        if abs((dates[i] - dates[j]).total_seconds()) <= window.total_seconds())
            if count >= cfg["failed_txn_count"]:
                flag_ids.add(ids[i])
    df.loc[df["Transaction_ID"].isin(flag_ids), "flag_failed_repeated"] = True
    return df


def _flag_unusual_frequency(df, cfg):
    if "Transaction_Date" not in df.columns:
        return df
    df["_date_only"] = df["Transaction_Date"].dt.date
    daily_counts = df.groupby(["Customer_ID", "_date_only"])["Transaction_ID"].count().reset_index()
    daily_counts.columns = ["Customer_ID", "_date_only", "_daily_count"]
    df = df.merge(daily_counts, on=["Customer_ID", "_date_only"], how="left")
    mask = df["_daily_count"] >= cfg["frequent_daily_count"]
    df.loc[mask, "flag_unusual_frequency"] = True
    df = df.drop(columns=["_date_only", "_daily_count"], errors="ignore")
    return df


def _flag_repeated_amounts(df, cfg):
    if "Transaction_Date" not in df.columns:
        return df
    df_sorted = df.sort_values(["Customer_ID", "Transaction_Amount", "Transaction_Date"])
    window    = timedelta(hours=cfg["repeated_amount_window_hrs"])
    flag_ids  = set()
    for (cid, amt), grp in df_sorted.groupby(["Customer_ID", "Transaction_Amount"]):
        if len(grp) < cfg["repeated_amount_count"]:
            continue
        dates = grp["Transaction_Date"].tolist()
        ids   = grp["Transaction_ID"].tolist()
        for i in range(len(dates)):
            count = sum(1 for j in range(len(dates))
                        if abs((dates[i] - dates[j]).total_seconds()) <= window.total_seconds())
            if count >= cfg["repeated_amount_count"]:
                flag_ids.add(ids[i])
    df.loc[df["Transaction_ID"].isin(flag_ids), "flag_repeated_amount"] = True
    return df


def _flag_late_night(df, cfg):
    # derive hour on-the-fly if column missing
    if "Hour" in df.columns:
        hour_s = pd.to_numeric(df["Hour"], errors="coerce").fillna(0).astype(int)
    elif "Transaction_Time" in df.columns:
        hour_s = (df["Transaction_Time"].astype(str).str[:2]
                  .str.extract(r"(\d+)")[0]
                  .pipe(pd.to_numeric, errors="coerce").fillna(0).astype(int))
    else:
        return df
    start, end   = cfg["late_night_start_hr"], cfg["late_night_end_hr"]
    threshold    = cfg["late_night_threshold"]
    mask = (hour_s >= start) & (hour_s < end) & (df["Transaction_Amount"] >= threshold)
    df.loc[mask, "flag_late_night"] = True
    return df


def _flag_exceeds_balance(df, cfg):
    if "Account_Balance" not in df.columns:
        return df
    mask = df["Transaction_Amount"] > df["Account_Balance"].fillna(np.inf)
    df.loc[mask, "flag_exceeds_balance"] = True
    return df


def _flag_shared_device(df, cfg):
    if "Device_ID" not in df.columns:
        return df
    device_cust  = df.groupby("Device_ID")["Customer_ID"].nunique()
    multi_device = device_cust[device_cust > 1].index
    df.loc[df["Device_ID"].isin(multi_device), "flag_shared_device"] = True
    return df


def _flag_same_merchant(df, cfg):
    if "Merchant_Name" not in df.columns or "Transaction_Date" not in df.columns:
        return df
    df_sorted = df.sort_values(["Customer_ID", "Merchant_Name", "Transaction_Date"])
    window    = timedelta(hours=cfg["same_merchant_window_hrs"])
    flag_ids  = set()
    for (cid, merch), grp in df_sorted.groupby(["Customer_ID", "Merchant_Name"]):
        if len(grp) < cfg["same_merchant_count"]:
            continue
        dates = grp["Transaction_Date"].tolist()
        ids   = grp["Transaction_ID"].tolist()
        for i in range(len(dates)):
            count = sum(1 for j in range(len(dates))
                        if abs((dates[i] - dates[j]).total_seconds()) <= window.total_seconds())
            if count >= cfg["same_merchant_count"]:
                flag_ids.add(ids[i])
    df.loc[df["Transaction_ID"].isin(flag_ids), "flag_same_merchant"] = True
    return df


def _flag_amount_spike(df):
    if "Transaction_Amount" not in df.columns:
        return df
    stats = df.groupby("Customer_ID")["Transaction_Amount"].agg(["mean", "std"]).reset_index()
    stats.columns = ["Customer_ID", "_cust_mean", "_cust_std"]
    df = df.merge(stats, on="Customer_ID", how="left")
    df["_cust_std"] = df["_cust_std"].fillna(0)
    mask = df["Transaction_Amount"] > (df["_cust_mean"] + 3 * df["_cust_std"])
    df.loc[mask, "flag_amount_spike"] = True
    df = df.drop(columns=["_cust_mean", "_cust_std"], errors="ignore")
    return df


def _flag_atm_suspicious(df, cfg):
    if "Transaction_Type" not in df.columns:
        return df
    atm = df[df["Transaction_Type"] == "ATM"]
    if "Transaction_Date" not in atm.columns or atm.empty:
        return df
    atm_counts = atm.groupby(["Customer_ID", atm["Transaction_Date"].dt.date])["Transaction_ID"].count().reset_index()
    atm_counts.columns = ["Customer_ID", "_atm_date", "_atm_count"]
    high_atm = atm_counts[atm_counts["_atm_count"] >= 4]
    for _, row in high_atm.iterrows():
        mask = (
            (df["Customer_ID"] == row["Customer_ID"])
            & (df["Transaction_Date"].dt.date == row["_atm_date"])
            & (df["Transaction_Type"] == "ATM")
        )
        df.loc[mask, "flag_atm_suspicious"] = True
    return df


def _flag_channel_shift(df):
    """
    MOD-06: Flag customers using an unusually rare transaction channel.
    A transaction is flagged if the customer has used this channel in <5% of their history
    AND the amount is above their personal mean.
    """
    if "Transaction_Type" not in df.columns:
        return df
    # Per customer compute channel usage rates
    chan_counts = df.groupby(["Customer_ID", "Transaction_Type"])["Transaction_ID"].count().reset_index()
    chan_counts.columns = ["Customer_ID", "Transaction_Type", "_chan_count"]
    cust_totals = df.groupby("Customer_ID")["Transaction_ID"].count().reset_index()
    cust_totals.columns = ["Customer_ID", "_cust_total"]
    chan_counts = chan_counts.merge(cust_totals, on="Customer_ID")
    chan_counts["_chan_rate"] = chan_counts["_chan_count"] / chan_counts["_cust_total"]

    # Per customer compute mean amount
    cust_means = df.groupby("Customer_ID")["Transaction_Amount"].mean().reset_index()
    cust_means.columns = ["Customer_ID", "_cust_mean_amt"]

    df = df.merge(
        chan_counts[["Customer_ID", "Transaction_Type", "_chan_rate"]],
        on=["Customer_ID", "Transaction_Type"], how="left"
    )
    df = df.merge(cust_means, on="Customer_ID", how="left")

    mask = (df["_chan_rate"].fillna(1.0) < 0.05) & (df["Transaction_Amount"] > df["_cust_mean_amt"].fillna(0))
    df.loc[mask, "flag_channel_shift"] = True
    df = df.drop(columns=["_chan_rate", "_cust_mean_amt"], errors="ignore")
    return df


def _aggregate_flags(df):
    rule_cols = [c for c in df.columns if c.startswith("flag_")]
    # vectorised approach — much faster than row-by-row
    df["Detected_Rules"]    = ""
    df["Rule_Descriptions"] = ""
    df["Risk_Priority"]     = "LOW"

    for col in rule_cols:
        rule_key = col.replace("flag_", "")
        if rule_key not in RISK_LEVELS:
            continue
        mask = df[col].astype(bool)
        df.loc[mask, "Detected_Rules"]    = df.loc[mask, "Detected_Rules"].apply(
            lambda x, k=rule_key: (x + "; " + k).lstrip("; ")
        )
        df.loc[mask, "Rule_Descriptions"] = df.loc[mask, "Rule_Descriptions"].apply(
            lambda x, d=RISK_LEVELS[rule_key][1]: (x + "; " + d).lstrip("; ")
        )

    # Priority: HIGH > MEDIUM > LOW
    has_high   = pd.Series(False, index=df.index)
    has_medium = pd.Series(False, index=df.index)
    for col in rule_cols:
        rule_key = col.replace("flag_", "")
        if rule_key not in RISK_LEVELS:
            continue
        level = RISK_LEVELS[rule_key][0]
        if level == "HIGH":
            has_high   = has_high   | df[col].astype(bool)
        elif level == "MEDIUM":
            has_medium = has_medium | df[col].astype(bool)

    df.loc[has_medium, "Risk_Priority"] = "MEDIUM"
    df.loc[has_high,   "Risk_Priority"] = "HIGH"
    return df


def _assign_final_category(df):
    any_flag = df["Detected_Rules"] != ""
    is_fraud = df["Fraud_Status"] == "Fraud"
    df["Detection_Category"] = "Genuine"
    df.loc[any_flag & ~is_fraud, "Detection_Category"] = "Suspicious"
    df.loc[is_fraud,              "Detection_Category"] = "Confirmed Fraud"
    return df


def _apply_composite_score(df):
    """
    MOD-05: Composite risk score (0-100).
    HIGH rule = 15 pts, MEDIUM rule = 8 pts.
    Risk bands: 0-24=LOW, 25-49=MEDIUM, 50-74=HIGH, 75+=CRITICAL
    """
    rule_cols = [c for c in df.columns if c.startswith("flag_")]
    df["Composite_Risk_Score"] = 0
    for col in rule_cols:
        rule_key = col.replace("flag_", "")
        if rule_key not in RISK_LEVELS:
            continue
        weight = _RULE_WEIGHTS.get(RISK_LEVELS[rule_key][0], 0)
        df["Composite_Risk_Score"] += df[col].astype(int) * weight
    df["Composite_Risk_Score"] = df["Composite_Risk_Score"].clip(upper=100)
    df["Risk_Band"] = pd.cut(
        df["Composite_Risk_Score"],
        bins=[-1, 24, 49, 74, 100],
        labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    ).astype(str)
    return df


# ── Summary helpers ───────────────────────────────────────────────────────────

def get_detection_summary(df: pd.DataFrame) -> dict:
    return {
        "confirmed_fraud"      : int((df["Detection_Category"] == "Confirmed Fraud").sum()),
        "suspicious"           : int((df["Detection_Category"] == "Suspicious").sum()),
        "genuine"              : int((df["Detection_Category"] == "Genuine").sum()),
        "total"                : len(df),
        "fraud_amount"         : float(df.loc[df["Detection_Category"] == "Confirmed Fraud", "Transaction_Amount"].sum()),
        "suspicious_exposure"  : float(df.loc[df["Detection_Category"] == "Suspicious", "Transaction_Amount"].sum()),
    }


def get_rule_frequency(df: pd.DataFrame) -> pd.DataFrame:
    rule_cols = [c for c in df.columns if c.startswith("flag_")]
    counts = {col.replace("flag_", ""): int(df[col].sum()) for col in rule_cols}
    result = pd.DataFrame(list(counts.items()), columns=["Rule", "Count"])
    result["Description"] = result["Rule"].map(lambda r: RISK_LEVELS.get(r, ("", r))[1])
    return result.sort_values("Count", ascending=False).reset_index(drop=True)


# ── MOD-04: Rule Co-occurrence Matrix ────────────────────────────────────────

def rule_cooccurrence_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    MOD-04: Build an NxN co-occurrence matrix for all flag_* columns.
    Cell [i][j] = number of transactions where both rule_i and rule_j are True.
    """
    rule_cols  = [c for c in df.columns if c.startswith("flag_")]
    rule_names = [c.replace("flag_", "") for c in rule_cols]
    flags      = df[rule_cols].astype(int)
    matrix     = flags.T.dot(flags)
    matrix.index   = rule_names
    matrix.columns = rule_names
    return matrix


def top_cooccurrence_pairs(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return the top N co-occurring rule pairs as a flat table."""
    matrix = rule_cooccurrence_matrix(df)
    rows   = []
    rules  = matrix.index.tolist()
    for i in range(len(rules)):
        for j in range(i + 1, len(rules)):
            count = int(matrix.iloc[i, j])
            if count > 0:
                rows.append({
                    "Rule_A"      : rules[i],
                    "Rule_B"      : rules[j],
                    "Co_Occurrences": count,
                    "Description_A": RISK_LEVELS.get(rules[i], ("", rules[i]))[1],
                    "Description_B": RISK_LEVELS.get(rules[j], ("", rules[j]))[1],
                })
    result = pd.DataFrame(rows).sort_values("Co_Occurrences", ascending=False).head(top_n)
    return result.reset_index(drop=True)
