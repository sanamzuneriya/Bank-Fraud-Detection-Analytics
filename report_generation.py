"""
report_generation.py — CSV and Excel report builders with filter metadata.
"""

import io
import pandas as pd
from datetime import datetime


def _add_meta(writer: pd.ExcelWriter, meta: dict, sheet: str = "Report Info"):
    """Write metadata / applied-filters sheet."""
    rows = [["Bank Fraud Detection & Transaction Analytics System"],
            ["Generated On", datetime.now().strftime("%Y-%m-%d %H:%M:%S")]]
    for k, v in meta.items():
        rows.append([str(k), str(v)])
    pd.DataFrame(rows).to_excel(writer, sheet_name=sheet, index=False, header=False)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def to_excel_bytes(sheets: dict[str, pd.DataFrame], meta: dict | None = None) -> bytes:
    """
    sheets = {"Sheet Name": df, ...}
    meta   = dict of filter/context info to write on a "Report Info" sheet.
    """
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        if meta:
            _add_meta(writer, meta)
        for sheet_name, df in sheets.items():
            safe_name = sheet_name[:31]  # Excel sheet name limit
            df.to_excel(writer, sheet_name=safe_name, index=False)
    return buf.getvalue()


# ── Report builders ───────────────────────────────────────────────────────────

def full_transaction_report(df: pd.DataFrame, filters: dict | None = None) -> bytes:
    return to_excel_bytes({"Transactions": df}, meta=filters or {})


def fraud_report(df: pd.DataFrame, filters: dict | None = None) -> bytes:
    confirmed = df[df.get("Detection_Category", pd.Series()) == "Confirmed Fraud"] if "Detection_Category" in df.columns else df[df["Fraud_Status"] == "Fraud"]
    return to_excel_bytes({"Confirmed Fraud": confirmed}, meta=filters or {})


def suspicious_report(df: pd.DataFrame, filters: dict | None = None) -> bytes:
    susp = df[df.get("Detection_Category", pd.Series()) == "Suspicious"] if "Detection_Category" in df.columns else df[df["Fraud_Status"] == "Suspicious"]
    return to_excel_bytes({"Suspicious Transactions": susp}, meta=filters or {})


def fraud_loss_report(df: pd.DataFrame, monthly_df: pd.DataFrame, filters: dict | None = None) -> bytes:
    fraud = df[df.get("Detection_Category", pd.Series()) == "Confirmed Fraud"] if "Detection_Category" in df.columns else df[df["Fraud_Status"] == "Fraud"]
    return to_excel_bytes(
        {"Fraud Details": fraud, "Monthly Loss": monthly_df},
        meta=filters or {},
    )


def state_report(state_df: pd.DataFrame, filters: dict | None = None) -> bytes:
    return to_excel_bytes({"State-wise Fraud": state_df}, meta=filters or {})


def city_report(city_df: pd.DataFrame, filters: dict | None = None) -> bytes:
    return to_excel_bytes({"City-wise Fraud": city_df}, meta=filters or {})


def area_report(area_df: pd.DataFrame, filters: dict | None = None) -> bytes:
    return to_excel_bytes({"Area-wise Fraud": area_df}, meta=filters or {})


def customer_report(cust_df: pd.DataFrame, filters: dict | None = None) -> bytes:
    return to_excel_bytes({"Customer Fraud Summary": cust_df}, meta=filters or {})


def recovery_report(df: pd.DataFrame, filters: dict | None = None) -> bytes:
    fraud = df[df.get("Detection_Category", pd.Series()) == "Confirmed Fraud"] if "Detection_Category" in df.columns else df[df["Fraud_Status"] == "Fraud"]
    if "Recovery_Status" in fraud.columns:
        recovery = fraud.groupby("Recovery_Status").agg(
            Count        = ("Transaction_ID", "count"),
            Total_Amount = ("Transaction_Amount", "sum"),
            Recovered    = ("Recovered_Amount", "sum"),
        ).reset_index()
    else:
        recovery = pd.DataFrame()
    return to_excel_bytes({"Recovery Summary": recovery, "Fraud Details": fraud}, meta=filters or {})


def monthly_trend_report(monthly_df: pd.DataFrame, filters: dict | None = None) -> bytes:
    return to_excel_bytes({"Monthly Trend": monthly_df}, meta=filters or {})


def investigation_report(cases_df: pd.DataFrame, filters: dict | None = None) -> bytes:
    return to_excel_bytes({"Fraud Cases": cases_df}, meta=filters or {})


def management_summary(metrics: dict, state_df: pd.DataFrame, monthly_df: pd.DataFrame) -> bytes:
    summary_rows = [
        {"Metric": k, "Value": v} for k, v in metrics.items()
    ]
    return to_excel_bytes(
        {
            "Executive Summary"   : pd.DataFrame(summary_rows),
            "State-wise Fraud"    : state_df,
            "Monthly Loss Trend"  : monthly_df,
        },
        meta={"Report": "Management Summary", "Date": datetime.now().strftime("%Y-%m-%d")},
    )


# ── MOD-26: Statistical Summary Report ───────────────────────────────────────

def statistical_report(
    stats_df: pd.DataFrame,
    benford_dict: dict,
    pareto_dict: dict,
    qoq_df: pd.DataFrame,
    mom_df: pd.DataFrame,
    filters: dict | None = None,
) -> bytes:
    """MOD-26: Multi-sheet statistical analysis Excel report."""
    sheets = {}
    if not stats_df.empty:
        sheets["Descriptive Statistics"] = stats_df
    if benford_dict.get("table") is not None and not benford_dict["table"].empty:
        sheets["Benford Analysis"] = benford_dict["table"]
    if pareto_dict.get("pareto_df") is not None and not pareto_dict["pareto_df"].empty:
        sheets["Pareto Analysis"] = pareto_dict["pareto_df"]
    if not qoq_df.empty:
        sheets["QoQ Growth"] = qoq_df
    if not mom_df.empty:
        sheets["MoM Growth"] = mom_df
    return to_excel_bytes(sheets, meta=filters or {})


# ── MOD-27: Customer Risk Intelligence Report ─────────────────────────────────

def customer_risk_report(
    rfm_df: pd.DataFrame,
    merchant_df: pd.DataFrame,
    deviation_summary: pd.DataFrame,
    filters: dict | None = None,
) -> bytes:
    """MOD-27: Consolidated customer risk intelligence Excel report."""
    sheets = {}
    if not rfm_df.empty:
        sheets["RFM Segmentation"] = rfm_df
    if not merchant_df.empty:
        sheets["Merchant Risk Profile"] = merchant_df
    if not deviation_summary.empty:
        sheets["Behavioral Deviation"] = deviation_summary
    return to_excel_bytes(sheets, meta=filters or {})
