"""
app.py — Bank Fraud Detection & Transaction Analytics System
Main Streamlit application entry point.
"""

import os
import sys
import warnings
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, date

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title = "Bank Fraud Detection & Analytics",
    page_icon  = "🏦",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── Imports from modules ──────────────────────────────────────────────────────
from modules.data_loader        import load_sample_data, load_uploaded_data, map_columns, REQUIRED_COLUMNS, get_missing_summary
from modules.data_cleaning      import (run_cleaning_pipeline, get_quality_score,
                                        benford_analysis, round_number_analysis)
from modules.fraud_detection    import (run_fraud_detection, get_detection_summary, get_rule_frequency,
                                        DEFAULT_CONFIG, rule_cooccurrence_matrix, top_cooccurrence_pairs)
from modules.transaction_analytics import (channel_summary, monthly_trend, daily_trend,
                                           status_summary, hourly_distribution,
                                           weekday_distribution, amount_statistics,
                                           quarterly_trend, yoy_comparison, intraday_burst_analysis)
from modules.fraud_loss_analysis   import (compute_loss_metrics, daily_loss, monthly_loss,
                                           yearly_loss, weekly_loss, recovery_breakdown,
                                           pareto_analysis, loss_volume_ratio)
from modules.geographical_analysis import (state_summary, city_summary, area_summary,
                                           top_fraud_locations, geo_fraud_percentage, hotspot_analysis,
                                           urban_tier_analysis, state_fraud_growth, geographic_concentration)
from modules.customer_analysis     import (customer_summary, get_customer_transactions,
                                           high_risk_customers, customer_timeline,
                                           rfm_segmentation, behavioral_deviation_score, merchant_risk_profile)
from modules.fraud_solutions        import (build_solution_table, get_recommendations,
                                            SCENARIOS, INVESTIGATION_STATUSES)
from modules.case_management        import (build_case_registry, filter_cases,
                                            update_case_status, case_summary_stats, STATUS_OPTIONS)
from modules.visualizations         import (bar_chart, line_chart, pie_chart, monthly_dual_axis,
                                            geographic_bar, fraud_scatter_map, recovery_waterfall,
                                            heatmap_weekday_hour, channel_radar, fraud_category_donut,
                                            kpi_gauge, moving_average_chart, benford_chart, pareto_chart,
                                            cooccurrence_heatmap, rfm_scatter, quarterly_comparison_chart,
                                            lorenz_curve_chart)
from modules.report_generation      import (to_csv_bytes, to_excel_bytes, full_transaction_report,
                                            fraud_report, suspicious_report, fraud_loss_report,
                                            state_report, city_report, area_report,
                                            customer_report, recovery_report,
                                            monthly_trend_report, investigation_report,
                                            management_summary, statistical_report, customer_risk_report)
from modules.statistical_analysis   import (descriptive_stats_full, z_score_analysis, z_score_summary,
                                            correlation_analysis, seasonality_index,
                                            percentile_bands, percentile_band_summary)
from modules.pattern_intelligence   import (amount_clustering, progressive_amount_detection,
                                            merchant_fraud_network, fraud_signature_patterns, velocity_metrics)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---- Base ---- */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #0D1B2A;
    color: #F4F7FC;
    font-family: 'Segoe UI', sans-serif;
}
[data-testid="stSidebar"] {
    background-color: #111f30;
    border-right: 1px solid #1e3251;
}
/* ---- KPI Cards ---- */
.kpi-card {
    background: linear-gradient(135deg, #1a2d44, #0f1e2f);
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 16px 20px;
    text-align: center;
    min-height: 110px;
}
.kpi-value  { font-size: 1.75rem; font-weight: 700; color: #1E90FF; margin: 4px 0; }
.kpi-label  { font-size: 0.78rem; color: #8899AA; text-transform: uppercase; letter-spacing: .06em; }
.kpi-delta  { font-size: 0.82rem; margin-top: 4px; }
.kpi-red    { color: #FF4B4B !important; }
.kpi-green  { color: #00C49F !important; }
.kpi-amber  { color: #FFA500 !important; }
/* ---- Section headers ---- */
.section-header {
    font-size: 1.1rem; font-weight: 600; color: #1E90FF;
    border-left: 3px solid #1E90FF; padding-left: 10px;
    margin: 18px 0 10px 0;
}
/* ---- Alert boxes ---- */
.alert-high   { background:#2d1a1a; border-left:4px solid #FF4B4B; padding:10px 14px; border-radius:6px; margin:6px 0; }
.alert-medium { background:#2d2516; border-left:4px solid #FFA500; padding:10px 14px; border-radius:6px; margin:6px 0; }
.alert-low    { background:#1a2d1e; border-left:4px solid #00C49F; padding:10px 14px; border-radius:6px; margin:6px 0; }
/* ---- Tables ---- */
[data-testid="stDataFrame"] { border-radius: 8px; }
/* ---- Buttons ---- */
.stButton > button {
    background-color: #1E4D8C; color: white; border: none;
    border-radius: 6px; padding: 6px 18px;
}
.stButton > button:hover { background-color: #2563EB; }
/* ---- Tabs ---- */
[data-baseweb="tab-list"] { background-color: #111f30; border-radius: 8px; }
[data-baseweb="tab"]      { color: #8899AA !important; }
[aria-selected="true"]    { color: #1E90FF !important; border-bottom: 2px solid #1E90FF !important; }
/* ---- Metrics ---- */
[data-testid="metric-container"] { background:#1a2535; border-radius:8px; padding:8px; }
</style>
""", unsafe_allow_html=True)


# ── Helper utilities ──────────────────────────────────────────────────────────

def fmt_inr(val: float) -> str:
    """Format as Indian Rupees with comma."""
    if val >= 1_00_00_000:
        return f"₹{val/1_00_00_000:.2f} Cr"
    elif val >= 1_00_000:
        return f"₹{val/1_00_000:.2f} L"
    else:
        return f"₹{val:,.0f}"


def kpi_card(label: str, value: str, color_class: str = "") -> str:
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value {color_class}">{value}</div>
    </div>"""


def alert_box(msg: str, level: str = "medium") -> str:
    return f'<div class="alert-{level}">{msg}</div>'


def section_header(title: str):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


def show_kpi_row(items: list[tuple]):
    """items = [(label, value, color_class), ...]"""
    cols = st.columns(len(items))
    for col, (lbl, val, cls) in zip(cols, items):
        col.markdown(kpi_card(lbl, val, cls), unsafe_allow_html=True)


# ── Session state initialisation ──────────────────────────────────────────────

def init_session():
    defaults = {
        "raw_df"        : None,
        "clean_df"      : None,
        "detected_df"   : None,
        "cases_df"      : None,
        "solutions_df"  : None,
        "clean_report"  : None,
        "data_source"   : "sample",
        "detection_run" : False,
        "fd_config"     : dict(DEFAULT_CONFIG),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ── Sidebar navigation ────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🏦 Bank Fraud Analytics")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        [
            "🏠 Executive Dashboard",
            "📊 Transaction Analytics",
            "🔍 Fraud Detection Center",
            "💸 Fraud Loss Analysis",
            "🗺️ Geographical Intelligence",
            "👤 Customer Analytics",
            "📈 Fraud Pattern Analysis",
            "📐 Statistical Analysis",
            "🧩 Pattern Intelligence",
            "🛡️ Fraud Solutions & Prevention",
            "📋 Fraud Case Management",
            "🗂️ Data Management",
            "📥 Reports & Downloads",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")

    # ── Global filters ────────────────────────────────────────────────────────
    if st.session_state.detected_df is not None:
        df_all = st.session_state.detected_df
        st.markdown("### 🔧 Global Filters")

        

        # Date range
        min_d = df_all["Transaction_Date"].min().date()
        max_d = df_all["Transaction_Date"].max().date()
        d_start = st.date_input("Start Date", value=min_d, min_value=date(1900, 1, 1), max_value=date(2100, 12, 31))
        d_end   = st.date_input("End Date",   value=max_d, min_value=date(1900, 1, 1), max_value=date(2100, 12, 31))

        states       = ["All"] + sorted(df_all["State"].dropna().unique().tolist())
        sel_state    = st.selectbox("State", states)
        cities       = ["All"] + sorted(df_all["City"].dropna().unique().tolist()) if sel_state == "All" else ["All"] + sorted(df_all[df_all["State"] == sel_state]["City"].dropna().unique().tolist())
        sel_city     = st.selectbox("City",  cities)
        txn_types    = ["All"] + sorted(df_all["Transaction_Type"].dropna().unique().tolist())
        sel_type     = st.selectbox("Transaction Type", txn_types)
        fraud_opts   = ["All", "Confirmed Fraud", "Suspicious", "Genuine"]
        sel_fraud    = st.selectbox("Fraud Status", fraud_opts)
        amt_min, amt_max = float(df_all["Transaction_Amount"].min()), float(df_all["Transaction_Amount"].max())
        sel_amt      = st.slider("Transaction Amount (₹)", amt_min, amt_max, (amt_min, amt_max), step=1000.0)
        cust_search  = st.text_input("Customer ID Search", placeholder="CUST...")

        if st.button("🔄 Reset Filters"):
            st.rerun()

        # Apply filters
        fdf = df_all.copy()
        fdf = fdf[(fdf["Transaction_Date"].dt.date >= d_start) & (fdf["Transaction_Date"].dt.date <= d_end)]
        if sel_state != "All":
            fdf = fdf[fdf["State"] == sel_state]
        if sel_city != "All":
            fdf = fdf[fdf["City"] == sel_city]
        if sel_type != "All":
            fdf = fdf[fdf["Transaction_Type"] == sel_type]
        if sel_fraud != "All":
            fdf = fdf[fdf["Detection_Category"] == sel_fraud]
        fdf = fdf[(fdf["Transaction_Amount"] >= sel_amt[0]) & (fdf["Transaction_Amount"] <= sel_amt[1])]
        if cust_search:
            fdf = fdf[fdf["Customer_ID"].str.contains(cust_search, case=False, na=False)]

        FILTERED_DF = fdf
        ACTIVE_FILTERS = {
            "Date Range"       : f"{d_start} → {d_end}",
            "State"            : sel_state,
            "City"             : sel_city,
            "Transaction Type" : sel_type,
            "Fraud Status"     : sel_fraud,
            "Amount Range"     : f"₹{sel_amt[0]:,.0f} – ₹{sel_amt[1]:,.0f}",
        }
        st.caption(f"**{len(FILTERED_DF):,}** rows after filters")
    else:
        FILTERED_DF   = None
        ACTIVE_FILTERS = {}

    st.markdown("---")
    st.caption("⚠️ Demo platform — no real banking operations performed.")
    st.caption("Built with Python • Streamlit • Pandas • NumPy • Plotly")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DATA MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

if page == "🗂️ Data Management":
    st.title("🗂️ Data Management")
    st.markdown("Load, upload and clean your transaction dataset.")

    tab1, tab2, tab3 = st.tabs(["📂 Load Data", "🧹 Data Cleaning", "🔬 Run Fraud Detection"])

    # ── Tab 1: Load data ──────────────────────────────────────────────────────
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Built-in Sample Dataset")
            st.markdown("Pre-loaded with **10,500+ realistic transactions** including genuine, suspicious and confirmed fraud cases.")
            if st.button("📥 Load Sample Dataset", use_container_width=True):
                with st.spinner("Generating sample dataset…"):
                    df = load_sample_data()
                    st.session_state.raw_df     = df
                    st.session_state.clean_df   = None
                    st.session_state.detected_df= None
                    st.session_state.data_source= "sample"
                    st.session_state.detection_run = False
                st.success(f"✅ Loaded {len(df):,} transactions.")

        with col2:
            st.subheader("Upload Custom CSV")
            st.markdown("Upload your own transaction CSV. Original file is **never modified**.")
            uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
            if uploaded:
                raw_upload = load_uploaded_data(uploaded)
                st.info(f"Uploaded: **{uploaded.name}** — {len(raw_upload):,} rows, {len(raw_upload.columns)} columns")
                st.markdown("**Column Mapping**")
                mapping = {}
                upload_cols = ["— skip —"] + raw_upload.columns.tolist()
                col_pairs = st.columns(2)
                for i, req in enumerate(REQUIRED_COLUMNS):
                    default_idx = upload_cols.index(req) if req in upload_cols else 0
                    mapping[req] = col_pairs[i % 2].selectbox(f"{req}", upload_cols, index=default_idx, key=f"map_{req}")
                if st.button("✅ Apply Mapping & Load", use_container_width=True):
                    df = map_columns(raw_upload, mapping)
                    st.session_state.raw_df      = df
                    st.session_state.clean_df    = None
                    st.session_state.detected_df = None
                    st.session_state.detection_run = False
                    st.success(f"✅ Mapped and loaded {len(df):,} rows.")

        if st.session_state.raw_df is not None:
            section_header("Dataset Preview")
            st.dataframe(st.session_state.raw_df.head(50), use_container_width=True)
            miss = get_missing_summary(st.session_state.raw_df)
            if not miss.empty:
                st.warning(f"⚠️ {miss['Missing Count'].sum():,} missing values detected across {len(miss)} columns.")
                st.dataframe(miss, use_container_width=True)

    # ── Tab 2: Data cleaning ──────────────────────────────────────────────────
    with tab2:
        if st.session_state.raw_df is None:
            st.info("👆 Load a dataset first.")
        else:
            st.subheader("🧹 Data Cleaning Pipeline")
            if st.button("▶️ Run Cleaning Pipeline", use_container_width=True):
                with st.spinner("Cleaning data…"):
                    clean_df, report = run_cleaning_pipeline(st.session_state.raw_df)
                    st.session_state.clean_df    = clean_df
                    st.session_state.clean_report= report
                    st.session_state.detected_df = None
                    st.session_state.detection_run = False
                st.success("✅ Cleaning complete.")

            if st.session_state.clean_report:
                r = st.session_state.clean_report
                qs = get_quality_score(r)
                section_header("Data Quality Report")
                show_kpi_row([
                    ("Original Rows",       f"{r.get('original_rows',0):,}",     ""),
                    ("Rows After Cleaning", f"{r.get('cleaned_rows',0):,}",      "kpi-green"),
                    ("Rows Removed",        f"{r.get('rows_removed',0):,}",      "kpi-amber"),
                    ("Quality Score",       f"{qs}/100",                         "kpi-green" if qs >= 80 else "kpi-amber"),
                ])
                st.markdown("<br>", unsafe_allow_html=True)
                report_items = {
                    "Missing Values Fixed"       : r.get("missing_fixed", 0),
                    "Duplicates Removed"         : r.get("duplicates_removed", 0),
                    "Negative Amounts Corrected" : r.get("negative_amounts", 0),
                    "Invalid Dates Fixed"        : r.get("invalid_dates", 0),
                    "Outliers Flagged"           : r.get("outliers_detected", 0),
                    "Recovery Inconsistencies"   : r.get("recovery_inconsistencies", 0),
                    "Invalid Status Fixed"       : r.get("invalid_fraud_status", 0),
                }
                col1, col2 = st.columns(2)
                for i, (k, v) in enumerate(report_items.items()):
                    (col1 if i % 2 == 0 else col2).metric(k, v)

                if r.get("outliers_detected", 0) > 0:
                    st.info(
                        f"📊 Outlier bounds (3×IQR): ₹{r.get('outlier_lower_bound',0):,.0f} – ₹{r.get('outlier_upper_bound',0):,.0f}. "
                        f"**{r.get('outliers_detected',0):,}** transactions flagged as statistical outliers."
                    )
                section_header("Cleaned Dataset Preview")
                st.dataframe(st.session_state.clean_df.head(50), use_container_width=True)

                dl_csv = to_csv_bytes(st.session_state.clean_df)
                st.download_button("⬇️ Download Cleaned CSV", dl_csv, "cleaned_transactions.csv", "text/csv")

    # ── Tab 3: Fraud detection ────────────────────────────────────────────────
    with tab3:
        base = st.session_state.clean_df or st.session_state.raw_df
        if base is None:
            st.info("👆 Load and clean a dataset first.")
        else:
            st.subheader("🔍 Rule-Based Fraud Detection Engine")
            with st.expander("⚙️ Configure Detection Thresholds"):
                cfg = st.session_state.fd_config
                c1, c2, c3 = st.columns(3)
                cfg["high_value_threshold"]     = c1.number_input("High-Value Threshold (₹)",         value=cfg["high_value_threshold"],     step=10000)
                cfg["rapid_txn_window_minutes"]  = c2.number_input("Rapid Txn Window (min)",            value=cfg["rapid_txn_window_minutes"],  step=1)
                cfg["rapid_txn_count"]           = c3.number_input("Rapid Txn Count",                   value=cfg["rapid_txn_count"],           step=1)
                cfg["frequent_daily_count"]      = c1.number_input("Max Daily Txns (frequency flag)",   value=cfg["frequent_daily_count"],      step=1)
                cfg["failed_txn_count"]          = c2.number_input("Failed Txn Count (window)",         value=cfg["failed_txn_count"],          step=1)
                cfg["late_night_threshold"]      = c3.number_input("Late-Night Amount Threshold (₹)",   value=cfg["late_night_threshold"],      step=5000)
                st.session_state.fd_config = cfg

            if st.button("🚀 Run Fraud Detection", use_container_width=True, type="primary"):
                with st.spinner("Analysing transactions with rule-based engine…"):
                    detected = run_fraud_detection(base, st.session_state.fd_config)
                    st.session_state.detected_df   = detected
                    st.session_state.detection_run = True
                    st.session_state.cases_df      = build_case_registry(detected)
                    st.session_state.solutions_df  = build_solution_table(detected)
                st.success("✅ Fraud detection complete!")
                st.rerun()

            if st.session_state.detection_run and st.session_state.detected_df is not None:
                det    = st.session_state.detected_df
                summ   = get_detection_summary(det)
                section_header("Detection Summary")
                show_kpi_row([
                    ("Total Transactions",  f"{summ['total']:,}",             ""),
                    ("Confirmed Fraud",     f"{summ['confirmed_fraud']:,}",   "kpi-red"),
                    ("Suspicious",          f"{summ['suspicious']:,}",        "kpi-amber"),
                    ("Genuine",             f"{summ['genuine']:,}",           "kpi-green"),
                    ("Fraud Amount",        fmt_inr(summ['fraud_amount']),    "kpi-red"),
                ])
                st.markdown("<br>", unsafe_allow_html=True)
                col1, col2 = st.columns(2)
                col1.plotly_chart(fraud_category_donut(summ["confirmed_fraud"], summ["suspicious"], summ["genuine"]), use_container_width=True)
                rule_freq = get_rule_frequency(det)
                col2.plotly_chart(bar_chart(rule_freq.head(10), x="Description", y="Count",
                                            title="Top Triggered Rules", orientation="h"), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: EXECUTIVE DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🏠 Executive Dashboard":
    st.title("🏠 Executive Dashboard")
    if FILTERED_DF is None:
        st.info("👈 Go to **Data Management** → Load dataset → Run Fraud Detection to begin.")
        st.stop()

    df = FILTERED_DF
    summ   = get_detection_summary(df)
    losses = compute_loss_metrics(df)
    ss     = status_summary(df)

    # ── KPIs ─────────────────────────────────────────────────────────────────
    section_header("Key Performance Indicators")
    show_kpi_row([
        ("Total Transactions",    f"{summ['total']:,}",                   ""),
        ("Transaction Volume",    fmt_inr(losses['total_transaction_vol']),""),
        ("Success Transactions",  f"{ss['success']:,}",                   "kpi-green"),
        ("Failed Transactions",   f"{ss['failed']:,}",                    "kpi-amber"),
        ("Confirmed Fraud Cases", f"{summ['confirmed_fraud']:,}",         "kpi-red"),
    ])
    st.markdown("<br>", unsafe_allow_html=True)
    show_kpi_row([
        ("Suspicious Transactions",f"{summ['suspicious']:,}",             "kpi-amber"),
        ("Total Fraud Loss",       fmt_inr(losses['gross_fraud_loss']),   "kpi-red"),
        ("Recovered Amount",       fmt_inr(losses['total_recovered']),    "kpi-green"),
        ("Unrecovered Amount",     fmt_inr(losses['net_financial_loss']), "kpi-red"),
        ("Fraud Percentage",       f"{losses['fraud_loss_percentage']}%", "kpi-amber"),
    ])
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts row 1 ─────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    monthly = monthly_trend(df)
    if not monthly.empty:
        col1.plotly_chart(monthly_dual_axis(monthly), use_container_width=True)
    col2.plotly_chart(fraud_category_donut(summ["confirmed_fraud"], summ["suspicious"], summ["genuine"]), use_container_width=True)

    # ── Charts row 2 ─────────────────────────────────────────────────────────
    col3, col4 = st.columns(2)
    ch = channel_summary(df)
    if not ch.empty:
        col3.plotly_chart(bar_chart(ch, x="Transaction_Type", y=["Total_Transactions", "Fraud_Count"],
                                    title="Channel: Volume vs Fraud", colors=["#1E90FF", "#FF4B4B"]), use_container_width=True)
    state_df = state_summary(df)
    if not state_df.empty:
        col4.plotly_chart(bar_chart(state_df.head(8), x="State", y="Fraud_Cases",
                                    title="Top States by Fraud Cases", colors=["#FF4B4B"], orientation="h"), use_container_width=True)

    # ── Recovery summary ─────────────────────────────────────────────────────
    section_header("Financial Impact Summary")
    gr, rec, net = losses['gross_fraud_loss'], losses['total_recovered'], losses['net_financial_loss']
    if gr > 0:
        st.plotly_chart(recovery_waterfall(gr, rec, net), use_container_width=True)

    # ── Recent fraud alerts ───────────────────────────────────────────────────
    section_header("Recent Fraud Alerts")
    fraud_rows = df[df["Detection_Category"] == "Confirmed Fraud"].sort_values("Transaction_Date", ascending=False).head(10)
    if not fraud_rows.empty:
        for _, row in fraud_rows.iterrows():
            st.markdown(alert_box(
                f"🔴 <b>FRAUD</b> | {row['Transaction_ID']} | {row['Customer_ID']} | "
                f"{fmt_inr(row['Transaction_Amount'])} | {row.get('City','')} | "
                f"{str(row['Transaction_Date'])[:10]} | {row.get('Rule_Descriptions','')}"
            ), unsafe_allow_html=True)
    else:
        st.info("No confirmed fraud in filtered range.")

    section_header("Recent Suspicious Alerts")
    susp_rows = df[df["Detection_Category"] == "Suspicious"].sort_values("Transaction_Date", ascending=False).head(5)
    for _, row in susp_rows.iterrows():
        st.markdown(alert_box(
            f"🟡 <b>SUSPICIOUS</b> | {row['Transaction_ID']} | {row['Customer_ID']} | "
            f"{fmt_inr(row['Transaction_Amount'])} | {row.get('City','')} | "
            f"{str(row['Transaction_Date'])[:10]} | {row.get('Rule_Descriptions','')}",
            level="medium",
        ), unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: TRANSACTION ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📊 Transaction Analytics":
    st.title("📊 Transaction Analytics")
    if FILTERED_DF is None:
        st.info("👈 Load and process data first.")
        st.stop()

    df = FILTERED_DF
    ss = status_summary(df)
    stats = amount_statistics(df)

    section_header("Transaction Overview")
    show_kpi_row([
        ("Total Transactions", f"{ss['total']:,}",          ""),
        ("Success Rate",       f"{ss['success_pct']}%",     "kpi-green"),
        ("Failed Rate",        f"{ss['failed_pct']}%",      "kpi-amber"),
        ("Fraud Rate",         f"{ss['fraud_pct']}%",       "kpi-red"),
        ("Avg Amount",         fmt_inr(stats['mean']),       ""),
    ])

    tab1, tab2, tab3, tab4 = st.tabs(["📅 Time Trends", "📡 Channel Analysis", "🕐 Time Patterns", "📐 Amount Statistics"])

    with tab1:
        monthly = monthly_trend(df)
        if not monthly.empty:
            st.plotly_chart(monthly_dual_axis(monthly), use_container_width=True)
            st.plotly_chart(line_chart(monthly, x="YearMonth",
                                       y=["Total_Txns", "Fraud_Txns"],
                                       title="Monthly Transaction vs Fraud Count",
                                       colors=["#1E90FF", "#FF4B4B"]), use_container_width=True)

    with tab2:
        ch = channel_summary(df)
        if not ch.empty:
            col1, col2 = st.columns(2)
            col1.plotly_chart(bar_chart(ch, x="Transaction_Type", y=["Total_Transactions", "Fraud_Count"],
                                        title="Channel Volume & Fraud Count",
                                        colors=["#1E90FF", "#FF4B4B"]), use_container_width=True)
            col2.plotly_chart(pie_chart(ch["Total_Amount"].tolist(), ch["Transaction_Type"].tolist(),
                                        "Transaction Volume by Channel"), use_container_width=True)
            st.plotly_chart(channel_radar(ch), use_container_width=True)
            st.dataframe(ch, use_container_width=True)

    with tab3:
        col1, col2 = st.columns(2)
        hourly = hourly_distribution(df)
        if not hourly.empty:
            col1.plotly_chart(bar_chart(hourly, x="Hour", y=["Total_Txns", "Fraud_Txns"],
                                        title="Hourly Transaction Distribution",
                                        colors=["#1E90FF", "#FF4B4B"]), use_container_width=True)
        weekday = weekday_distribution(df)
        if not weekday.empty:
            col2.plotly_chart(bar_chart(weekday, x="Day_of_Week", y=["Total_Txns", "Fraud_Txns"],
                                        title="Weekday Transaction Distribution",
                                        colors=["#1E90FF", "#FF4B4B"]), use_container_width=True)
        st.plotly_chart(heatmap_weekday_hour(df), use_container_width=True)

    with tab4:
        section_header("Descriptive Statistics — Transaction Amount")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Mean",   fmt_inr(stats["mean"]))
        c2.metric("Median", fmt_inr(stats["median"]))
        c3.metric("Std Dev",fmt_inr(stats["std"]))
        c4.metric("Min",    fmt_inr(stats["min"]))
        c5.metric("Max",    fmt_inr(stats["max"]))
        st.metric("IQR", fmt_inr(stats["iqr"]))


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: FRAUD DETECTION CENTER
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🔍 Fraud Detection Center":
    st.title("🔍 Fraud Detection Center")
    if FILTERED_DF is None:
        st.info("👈 Load and run fraud detection first.")
        st.stop()

    df = FILTERED_DF
    summ = get_detection_summary(df)

    section_header("Detection Summary")
    show_kpi_row([
        ("Total Analysed",      f"{summ['total']:,}",           ""),
        ("Confirmed Fraud",     f"{summ['confirmed_fraud']:,}", "kpi-red"),
        ("Suspicious",          f"{summ['suspicious']:,}",      "kpi-amber"),
        ("Genuine",             f"{summ['genuine']:,}",         "kpi-green"),
        ("Fraud Exposure",      fmt_inr(summ['fraud_amount']),  "kpi-red"),
    ])
    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["🔴 Confirmed Fraud", "🟡 Suspicious", "✅ Genuine", "📊 Rule Frequency"])

    confirmed_cols = ["Transaction_ID", "Customer_ID", "Transaction_Date", "Transaction_Amount",
                      "Transaction_Type", "City", "State", "Rule_Descriptions", "Risk_Priority",
                      "Recovery_Status", "Recovered_Amount"]

    with tab1:
        fraud_df = df[df["Detection_Category"] == "Confirmed Fraud"].copy()
        st.markdown(f"**{len(fraud_df):,} confirmed fraud transactions** (based on dataset fraud label)")
        disp_cols = [c for c in confirmed_cols if c in fraud_df.columns]
        st.dataframe(fraud_df[disp_cols].sort_values("Transaction_Amount", ascending=False), use_container_width=True)

    with tab2:
        susp_df = df[df["Detection_Category"] == "Suspicious"].copy()
        st.markdown(f"**{len(susp_df):,} suspicious transactions** (rule triggered, not confirmed fraud)")
        st.info("⚠️ These transactions triggered detection rules but are **not classified as confirmed fraud**. Further investigation is required.")
        disp_cols = [c for c in confirmed_cols if c in susp_df.columns]
        st.dataframe(susp_df[disp_cols].sort_values("Transaction_Amount", ascending=False), use_container_width=True)

    with tab3:
        gen_df = df[df["Detection_Category"] == "Genuine"].copy()
        st.markdown(f"**{len(gen_df):,} genuine transactions**")
        disp_cols = ["Transaction_ID", "Customer_ID", "Transaction_Date", "Transaction_Amount", "Transaction_Type", "City", "State", "Transaction_Status"]
        st.dataframe(gen_df[[c for c in disp_cols if c in gen_df.columns]].head(500), use_container_width=True)

    with tab4:
        rf = get_rule_frequency(df)
        st.plotly_chart(bar_chart(rf, x="Description", y="Count",
                                  title="Rule Trigger Frequency", colors=["#FFA500"], orientation="h"), use_container_width=True)
        st.dataframe(rf, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: FRAUD LOSS ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "💸 Fraud Loss Analysis":
    st.title("💸 Fraud Financial Loss Analysis")
    if FILTERED_DF is None:
        st.info("👈 Load and run fraud detection first.")
        st.stop()

    df     = FILTERED_DF
    losses = compute_loss_metrics(df)
    gr     = losses["gross_fraud_loss"]
    rec    = losses["total_recovered"]
    net    = losses["net_financial_loss"]

    section_header("Core Financial Metrics")
    show_kpi_row([
        ("Confirmed Fraud Cases",   f"{losses['confirmed_fraud_cases']:,}",   "kpi-red"),
        ("Gross Fraud Loss",        fmt_inr(gr),                              "kpi-red"),
        ("Total Recovered",         fmt_inr(rec),                             "kpi-green"),
        ("Net Financial Loss",      fmt_inr(net),                             "kpi-red"),
        ("Recovery Rate",           f"{losses['recovery_percentage']}%",      "kpi-green"),
    ])
    st.markdown("<br>", unsafe_allow_html=True)
    show_kpi_row([
        ("Avg Fraud Amount",    fmt_inr(losses['avg_fraud_amount']), ""),
        ("Max Fraud Amount",    fmt_inr(losses['max_fraud_amount']), "kpi-red"),
        ("Min Fraud Amount",    fmt_inr(losses['min_fraud_amount']), ""),
        ("Unrecovered Amount",  fmt_inr(losses['unrecovered_amount']), "kpi-red"),
        ("Fraud Loss %",        f"{losses['fraud_loss_percentage']}%","kpi-amber"),
    ])
    st.markdown("<br>", unsafe_allow_html=True)

    if gr > 0:
        st.plotly_chart(recovery_waterfall(gr, rec, net), use_container_width=True)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📅 Monthly", "📆 Daily", "🗓️ Yearly", "🔄 Recovery", "📉 Pareto Analysis", "📈 MoM/QoQ Growth"])

    with tab1:
        mdf = monthly_loss(df)
        if not mdf.empty:
            st.plotly_chart(bar_chart(mdf, x="YearMonth", y=["Fraud_Amount", "Recovered", "Net_Loss"],
                                      title="Monthly Fraud Loss vs Recovery",
                                      colors=["#FF4B4B", "#00C49F", "#FFA500"]), use_container_width=True)
            st.dataframe(mdf, use_container_width=True)
            best = mdf.nlargest(1, "Fraud_Amount").iloc[0]
            st.warning(f"Highest fraud month: **{best['YearMonth']}** — Rs {best['Fraud_Amount']:,.0f}")

    with tab2:
        ddf = daily_loss(df)
        if not ddf.empty:
            st.plotly_chart(moving_average_chart(ddf), use_container_width=True)
            st.plotly_chart(line_chart(ddf, x="Date", y=["Fraud_Amount", "Net_Loss"],
                                       title="Daily Fraud Loss Trend",
                                       colors=["#FF4B4B", "#FFA500"]), use_container_width=True)
            best_d = ddf.nlargest(1, "Fraud_Amount").iloc[0]
            st.warning(f"Highest fraud day: **{best_d['Date']}** — Rs {best_d['Fraud_Amount']:,.0f}")

    with tab3:
        ydf = yearly_loss(df)
        if not ydf.empty:
            st.plotly_chart(bar_chart(ydf, x="Year", y=["Fraud_Amount", "Recovered"],
                                      title="Yearly Fraud Loss vs Recovery",
                                      colors=["#FF4B4B", "#00C49F"]), use_container_width=True)
            st.dataframe(ydf, use_container_width=True)

    with tab4:
        rdf = recovery_breakdown(df)
        if not rdf.empty:
            col1, col2 = st.columns(2)
            col1.plotly_chart(pie_chart(rdf["Count"].tolist(), rdf["Recovery_Status"].tolist(),
                                        "Recovery Status Distribution"), use_container_width=True)
            col2.plotly_chart(bar_chart(rdf, x="Recovery_Status", y="Total_Amount",
                                        title="Total Amount by Recovery Status",
                                        colors=["#1E90FF"]), use_container_width=True)
            st.dataframe(rdf, use_container_width=True)

    # MOD-31 — Tab 5: Pareto Analysis
    with tab5:
        section_header("Pareto Analysis — Loss Concentration")
        pareto = pareto_analysis(df)
        if pareto.get("total_fraud_cases", 0) > 0:
            show_kpi_row([
                ("Total Fraud Cases",         f"{pareto['total_fraud_cases']:,}",        "kpi-red"),
                ("Cases for 80% of Loss",     f"{pareto['cases_for_80pct_loss']:,}",     "kpi-amber"),
                ("% Cases for 80% Loss",      f"{pareto['pct_cases_for_80pct']}%",       "kpi-amber"),
                ("Top 20% Cases Cover",       f"{pareto['top_20pct_loss_pct']}% of Loss","kpi-red"),
                ("Top 20% Loss Amount",       fmt_inr(pareto['top_20pct_loss']),         "kpi-red"),
            ])
            st.markdown("<br>", unsafe_allow_html=True)
            st.plotly_chart(pareto_chart(pareto["pareto_df"]), use_container_width=True)
            st.dataframe(pareto["pareto_df"].head(100), use_container_width=True)
        else:
            st.info("No confirmed fraud data available for Pareto analysis.")

    # MOD-31 — Tab 6: MoM / QoQ Growth
    with tab6:
        section_header("Month-over-Month Growth")
        mdf_mom = monthly_loss(df)
        if not mdf_mom.empty and "MoM_Amount_%" in mdf_mom.columns:
            st.dataframe(mdf_mom[["YearMonth", "Fraud_Cases", "Fraud_Amount", "MoM_Cases_%", "MoM_Amount_%"]].tail(24), use_container_width=True)
        section_header("Quarter-over-Quarter Growth")
        qdf = quarterly_trend(df)
        if not qdf.empty:
            st.plotly_chart(quarterly_comparison_chart(qdf), use_container_width=True)
            st.dataframe(qdf, use_container_width=True)
        section_header("Loss-to-Volume Ratio Trend")
        lvr = loss_volume_ratio(df)
        if not lvr.empty:
            st.plotly_chart(line_chart(lvr, x="YearMonth", y="Loss_Volume_Ratio_%",
                                       title="Monthly Fraud Loss as % of Total Transaction Volume",
                                       colors=["#FF4B4B"]), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: GEOGRAPHICAL INTELLIGENCE
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🗺️ Geographical Intelligence":
    st.title("🗺️ Geographical Fraud Intelligence")
    if FILTERED_DF is None:
        st.info("👈 Load and run fraud detection first.")
        st.stop()

    df = FILTERED_DF
    state_df = state_summary(df)
    geo_pct  = geo_fraud_percentage(df)
    hotspot  = hotspot_analysis(df)

    section_header("Geographic Overview")
    if not state_df.empty:
        top_state = state_df.iloc[0]
        show_kpi_row([
            ("States Analysed",         f"{len(state_df)}",                    ""),
            ("Highest Fraud State",     str(top_state["State"]),               "kpi-red"),
            ("Highest Fraud Cases",     f"{int(top_state['Fraud_Cases']):,}",  "kpi-red"),
            ("Highest State Loss",      fmt_inr(top_state["Fraud_Amount"]),    "kpi-red"),
            ("Fraud Hotspots Detected", f"{len(hotspot)}",                     "kpi-amber"),
        ])
        st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["🗺️ Map View", "🏛️ State Analysis", "🏙️ City Analysis", "📍 Area Analysis"])

    with tab1:
        if not state_df.empty:
            st.plotly_chart(fraud_scatter_map(state_df), use_container_width=True)
        section_header("Top 10 Fraud-Affected Cities")
        top_cities = top_fraud_locations(df, 10, "Fraud_Cases")
        if not top_cities.empty:
            st.plotly_chart(bar_chart(top_cities, x="City", y="Fraud_Cases",
                                      title="Top 10 Fraud Cities", colors=["#FF4B4B"], orientation="h"), use_container_width=True)

    with tab2:
        if not state_df.empty:
            st.plotly_chart(bar_chart(state_df, x="State", y=["Fraud_Cases", "Total_Txns"],
                                      title="State-wise Fraud vs Total Transactions",
                                      colors=["#FF4B4B", "#1E90FF"]), use_container_width=True)
            st.plotly_chart(bar_chart(state_df, x="State", y="Fraud_Amount",
                                      title="State-wise Total Fraud Amount (₹)",
                                      colors=["#FFA500"], orientation="h"), use_container_width=True)
            st.dataframe(state_df, use_container_width=True)

    with tab3:
        states_list = ["All"] + sorted(df["State"].dropna().unique().tolist())
        sel_s       = st.selectbox("Select State for City Analysis", states_list, key="geo_state")
        city_df     = city_summary(df, None if sel_s == "All" else sel_s)
        if not city_df.empty:
            st.plotly_chart(bar_chart(city_df.head(15), x="City", y="Fraud_Cases",
                                      title=f"City Fraud Cases — {sel_s}", colors=["#FF4B4B"]), use_container_width=True)
            st.plotly_chart(bar_chart(city_df.head(15), x="City", y="Fraud_Amount",
                                      title=f"City Fraud Amount — {sel_s}", colors=["#FFA500"]), use_container_width=True)
            st.dataframe(city_df, use_container_width=True)

    with tab4:
        cities_list = ["All"] + sorted(df["City"].dropna().unique().tolist())
        sel_c       = st.selectbox("Select City for Area Analysis", cities_list, key="geo_city")
        area_df     = area_summary(df, None if sel_c == "All" else sel_c)
        if not area_df.empty:
            st.plotly_chart(bar_chart(area_df.head(15), x="Area", y="Fraud_Amount",
                                      title=f"Area-wise Fraud Loss — {sel_c}", colors=["#FF4B4B"], orientation="h"), use_container_width=True)
            st.dataframe(area_df.head(50), use_container_width=True)
        section_header("Fraud Hotspots (High Cases + High Loss)")
        if not hotspot.empty:
            st.dataframe(hotspot, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: CUSTOMER ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "👤 Customer Analytics":
    st.title("👤 Customer Transaction Intelligence")
    if FILTERED_DF is None:
        st.info("👈 Load and run fraud detection first.")
        st.stop()

    df = FILTERED_DF

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📋 Customer Summary", "🔍 Customer Lookup", "⚠️ High-Risk Customers", "📊 RFM Segmentation", "📉 Behavioral Deviation"])

    with tab1:
        cust_df = customer_summary(df)
        section_header("Customer Fraud Summary")
        show_kpi_row([
            ("Total Customers",    f"{len(cust_df):,}",                             ""),
            ("Customers w/ Fraud", f"{(cust_df['Fraud_Count'] > 0).sum():,}",       "kpi-red"),
            ("Avg Fraud per Cust", f"{cust_df['Fraud_Count'].mean():.2f}",          ""),
            ("Max Fraud Cases",    f"{int(cust_df['Fraud_Count'].max()):,}",        "kpi-red"),
            ("Total Unrecovered",  fmt_inr(cust_df["Unrecovered"].sum()),           "kpi-red"),
        ])
        st.markdown("<br>", unsafe_allow_html=True)
        st.dataframe(cust_df.head(200), use_container_width=True)

    with tab2:
        cust_id_input = st.text_input("Enter Customer ID", placeholder="CUST000001")
        if cust_id_input:
            cust_history = get_customer_transactions(df, cust_id_input)
            if cust_history.empty:
                st.warning(f"No transactions found for **{cust_id_input}**.")
            else:
                st.success(f"Found **{len(cust_history):,}** transactions for {cust_id_input}")
                # Quick stats
                fraud_c = int((cust_history.get("Detection_Category", pd.Series()) == "Confirmed Fraud").sum())
                susp_c  = int((cust_history.get("Detection_Category", pd.Series()) == "Suspicious").sum())
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total Txns",       f"{len(cust_history):,}")
                col2.metric("Confirmed Fraud",  fraud_c)
                col3.metric("Suspicious",       susp_c)
                col4.metric("Total Amount",     fmt_inr(cust_history["Transaction_Amount"].sum()))
                # Timeline
                timeline = customer_timeline(df, cust_id_input)
                st.plotly_chart(line_chart(timeline.reset_index(), x="Transaction_Date", y="Transaction_Amount",
                                           title=f"Transaction Timeline — {cust_id_input}"), use_container_width=True)
                st.dataframe(cust_history, use_container_width=True)

    with tab3:
        section_header("High-Risk Customers (≥2 confirmed fraud transactions)")
        hr = high_risk_customers(df, min_fraud=2)
        st.dataframe(hr, use_container_width=True)
        if not hr.empty:
            st.plotly_chart(bar_chart(hr.head(15), x="Customer_ID", y="Fraud_Count",
                                      title="High-Risk Customers by Fraud Count", colors=["#FF4B4B"]), use_container_width=True)

    # MOD-30 — Tab 4: RFM Segmentation
    with tab4:
        section_header("RFM Customer Risk Segmentation")
        rfm_df = rfm_segmentation(df)
        if not rfm_df.empty:
            seg_counts = rfm_df["RFM_Segment"].value_counts()
            col1, col2 = st.columns(2)
            col1.plotly_chart(pie_chart(seg_counts.values.tolist(), seg_counts.index.tolist(),
                                        "Customer Segment Distribution"), use_container_width=True)
            col2.plotly_chart(rfm_scatter(rfm_df), use_container_width=True)
            st.dataframe(rfm_df.drop(columns=["Last_Transaction"], errors="ignore").head(200), use_container_width=True)
        else:
            st.info("Insufficient data for RFM segmentation.")

    # MOD-30 — Tab 5: Behavioral Deviation
    with tab5:
        section_header("Behavioral Deviation Scoring (Rolling 30-Day Baseline)")
        with st.spinner("Computing deviation scores..."):
            dev_df = behavioral_deviation_score(df)
        if not dev_df.empty and "Deviation_Score" in dev_df.columns:
            extreme = dev_df[dev_df["Deviation_Band"] == "Extreme"]
            show_kpi_row([
                ("Total Scored",         f"{dev_df['Deviation_Score'].notna().sum():,}",   ""),
                ("Extreme Deviations",   f"{len(extreme):,}",                              "kpi-red"),
                ("Significant",          f"{(dev_df['Deviation_Band']=='Significant').sum():,}", "kpi-amber"),
                ("Avg Deviation Score",  f"{dev_df['Deviation_Score'].abs().mean():.2f}", ""),
                ("Max Deviation Score",  f"{dev_df['Deviation_Score'].abs().max():.2f}",  "kpi-red"),
            ])
            st.markdown("<br>", unsafe_allow_html=True)
            dev_summary = dev_df.groupby("Deviation_Band")["Transaction_ID"].count().reset_index()
            dev_summary.columns = ["Band", "Count"]
            st.plotly_chart(bar_chart(dev_summary, x="Band", y="Count",
                                      title="Transactions by Deviation Band", colors=["#FF4B4B"]), use_container_width=True)
            show_cols = ["Transaction_ID", "Customer_ID", "Transaction_Amount", "Transaction_Date",
                         "Deviation_Score", "Deviation_Band", "Detection_Category"]
            st.dataframe(extreme[[c for c in show_cols if c in extreme.columns]].head(200), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: FRAUD PATTERN ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📈 Fraud Pattern Analysis":
    st.title("📈 Fraud Pattern & Trend Analysis")
    if FILTERED_DF is None:
        st.info("👈 Load and run fraud detection first.")
        st.stop()

    df = FILTERED_DF

    tab1, tab2, tab3, tab4 = st.tabs(["🔁 Common Patterns", "⏰ Time Patterns", "💵 Amount Patterns", "📊 Comparative"])

    with tab1:
        section_header("Most Common Fraud Detection Reasons")
        fraud_df = df[df["Detection_Category"] == "Confirmed Fraud"]
        if "Fraud_Reason" in fraud_df.columns and not fraud_df.empty:
            reason_counts = fraud_df["Fraud_Reason"].value_counts().reset_index()
            reason_counts.columns = ["Fraud_Reason", "Count"]
            st.plotly_chart(bar_chart(reason_counts, x="Fraud_Reason", y="Count",
                                      title="Common Fraud Reasons", colors=["#FF4B4B"], orientation="h"), use_container_width=True)
        rule_freq = get_rule_frequency(df)
        st.plotly_chart(bar_chart(rule_freq, x="Description", y="Count",
                                  title="Rule Trigger Frequency (All Flagged)", orientation="h"), use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        hourly = hourly_distribution(df)
        if not hourly.empty:
            col1.plotly_chart(bar_chart(hourly, x="Hour", y="Fraud_Txns",
                                        title="Fraud by Hour of Day", colors=["#FF4B4B"]), use_container_width=True)
        weekday = weekday_distribution(df)
        if not weekday.empty:
            col2.plotly_chart(bar_chart(weekday, x="Day_of_Week", y="Fraud_Txns",
                                        title="Fraud by Day of Week", colors=["#FFA500"]), use_container_width=True)
        st.plotly_chart(heatmap_weekday_hour(df), use_container_width=True)

    with tab3:
        fraud_df = df[df["Detection_Category"] == "Confirmed Fraud"]
        if not fraud_df.empty:
            stats = amount_statistics(fraud_df)
            section_header("Fraud Amount Statistics")
            c1,c2,c3,c4,c5 = st.columns(5)
            c1.metric("Mean",    fmt_inr(stats["mean"]))
            c2.metric("Median",  fmt_inr(stats["median"]))
            c3.metric("Std Dev", fmt_inr(stats["std"]))
            c4.metric("Max",     fmt_inr(stats["max"]))
            c5.metric("IQR",     fmt_inr(stats["iqr"]))
            # Amount bucket distribution
            bins = [0, 1000, 10000, 50000, 100000, 500000, float("inf")]
            labels = ["0-1K", "1K-10K", "10K-50K", "50K-100K", "100K-500K", "500K+"]
            fraud_df = fraud_df.copy()
            fraud_df["Amount_Bucket"] = pd.cut(fraud_df["Transaction_Amount"], bins=bins, labels=labels)
            bucket_counts = fraud_df["Amount_Bucket"].value_counts().sort_index().reset_index()
            bucket_counts.columns = ["Amount_Range", "Count"]
            st.plotly_chart(bar_chart(bucket_counts, x="Amount_Range", y="Count",
                                      title="Fraud Amount Distribution", colors=["#FF4B4B"]), use_container_width=True)

    with tab4:
        section_header("Comparative Analysis")
        compare_by = st.selectbox("Compare By", ["State", "Transaction_Type", "Month_Name"])
        if compare_by in df.columns:
            unique_vals = df[compare_by].dropna().unique().tolist()
            if len(unique_vals) >= 2:
                col1, col2 = st.columns(2)
                a = col1.selectbox("Select A", unique_vals, index=0,          key="cmp_a")
                b = col2.selectbox("Select B", unique_vals, index=min(1, len(unique_vals)-1), key="cmp_b")
                dfa = df[df[compare_by] == a]
                dfb = df[df[compare_by] == b]
                metrics_a = compute_loss_metrics(dfa)
                metrics_b = compute_loss_metrics(dfb)
                compare_rows = pd.DataFrame({
                    "Metric"  : ["Transactions","Confirmed Fraud","Gross Loss","Recovered","Net Loss","Recovery %"],
                    str(a)    : [
                        metrics_a["total_transactions"], metrics_a["confirmed_fraud_cases"],
                        fmt_inr(metrics_a["gross_fraud_loss"]), fmt_inr(metrics_a["total_recovered"]),
                        fmt_inr(metrics_a["net_financial_loss"]), f"{metrics_a['recovery_percentage']}%",
                    ],
                    str(b)    : [
                        metrics_b["total_transactions"], metrics_b["confirmed_fraud_cases"],
                        fmt_inr(metrics_b["gross_fraud_loss"]), fmt_inr(metrics_b["total_recovered"]),
                        fmt_inr(metrics_b["net_financial_loss"]), f"{metrics_b['recovery_percentage']}%",
                    ],
                })
                st.dataframe(compare_rows, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: STATISTICAL ANALYSIS (MOD-28)
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📐 Statistical Analysis":
    st.title("📐 Statistical Analysis Center")
    if FILTERED_DF is None:
        st.info("👈 Load and run fraud detection first.")
        st.stop()

    df = FILTERED_DF
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Descriptive Stats", "📈 Benford's Law", "🔗 Correlation",
        "📅 Seasonality", "🎯 Amount Patterns"
    ])

    with tab1:
        section_header("Full Descriptive Statistics")
        stats_df = descriptive_stats_full(df)
        if not stats_df.empty:
            st.dataframe(stats_df, use_container_width=True)
        section_header("Z-Score Band Distribution")
        z_df = z_score_analysis(df)
        z_summary = z_score_summary(z_df)
        if not z_summary.empty:
            col1, col2 = st.columns(2)
            col1.plotly_chart(bar_chart(z_summary, x="Global_Z_Band", y="Count",
                                        title="Transactions by Z-Score Band", colors=["#1E90FF"]), use_container_width=True)
            col2.dataframe(z_summary, use_container_width=True)
        section_header("Percentile Band Analysis")
        pb_df = percentile_band_summary(df)
        if not pb_df.empty:
            st.plotly_chart(bar_chart(pb_df, x="Amount_Band", y=["Total_Txns", "Fraud_Txns"],
                                      title="Transaction Count & Fraud by Percentile Band",
                                      colors=["#1E90FF", "#FF4B4B"]), use_container_width=True)

    with tab2:
        section_header("Benford's Law Analysis — Transaction Amount First-Digit Distribution")
        benford = benford_analysis(df)
        if benford.get("table") is not None and not benford["table"].empty:
            show_kpi_row([
                ("Total Amounts Analysed", f"{benford.get('total_amounts', 0):,}", ""),
                ("MAD Score",              f"{benford['MAD']}",                    "kpi-amber"),
                ("Conformance Level",      benford["Conformance"],                 "kpi-green" if "Close" in benford["Conformance"] else "kpi-amber"),
            ])
            st.markdown("<br>", unsafe_allow_html=True)
            st.plotly_chart(benford_chart(benford["table"], benford["MAD"], benford["Conformance"]), use_container_width=True)
            st.dataframe(benford["table"], use_container_width=True)
            with st.expander("Understanding Benford's Law"):
                st.markdown("""
**Benford's Law** states that in naturally occurring numerical data, the first digit is likely to be small.
Digit 1 appears as the leading digit ~30% of the time, digit 2 ~17.6%, and so on.

| MAD Score | Conformance Level |
|---|---|
| < 0.6 | Close Conformance — data appears genuine |
| 0.6 – 1.2 | Acceptable |
| 1.2 – 1.5 | Marginal — warrants investigation |
| > 1.5 | Nonconformance — possible data manipulation |
                """)
        else:
            st.info("No amount data available.")

    with tab3:
        section_header("Pearson Correlation Analysis")
        corr_df = correlation_analysis(df)
        if not corr_df.empty:
            st.plotly_chart(cooccurrence_heatmap(corr_df), use_container_width=True)
            st.dataframe(corr_df, use_container_width=True)
            st.info("Positive correlation: variables increase together. Negative: inverse relationship. 1.0 = perfect positive, -1.0 = perfect negative.")
        else:
            st.info("Insufficient numeric columns for correlation.")

    with tab4:
        section_header("Fraud Seasonality Index by Month")
        seas_df = seasonality_index(df)
        if not seas_df.empty:
            st.plotly_chart(bar_chart(seas_df, x="Month_Name", y="Seasonality_Index",
                                      title="Fraud Seasonality Index (>1.0 = Above-Average Fraud Month)",
                                      colors=["#FF4B4B"]), use_container_width=True)
            st.dataframe(seas_df, use_container_width=True)
            st.info("Index > 1.2 = High Fraud Month | Index < 0.8 = Low Fraud Month | 0.8-1.2 = Average")
        else:
            st.info("Insufficient date data for seasonality analysis.")

    with tab5:
        section_header("Amount Clustering — Fraud Rate by Amount Range")
        cluster_df = amount_clustering(df)
        if not cluster_df.empty:
            st.plotly_chart(bar_chart(cluster_df, x="Amount_Range", y="Fraud_Rate_%",
                                      title="Fraud Rate % by Amount Cluster", colors=["#FF4B4B"]), use_container_width=True)
            st.dataframe(cluster_df, use_container_width=True)
        section_header("Round-Number Bias Analysis")
        rna = round_number_analysis(df)
        if rna:
            show_kpi_row([
                ("Total Transactions",  f"{rna['total_transactions']:,}",  ""),
                ("Round (div by 500)",  f"{rna['round_any_count']:,}",     "kpi-amber"),
                ("Round Number Rate",   f"{rna['round_rate_%']}%",         "kpi-amber"),
                ("Baseline Rate",       f"{rna['baseline_rate_%']}%",      ""),
                ("Assessment",          rna['assessment'][:30],            "kpi-red" if rna['elevated'] else "kpi-green"),
            ])


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PATTERN INTELLIGENCE (MOD-29)
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🧩 Pattern Intelligence":
    st.title("🧩 Advanced Pattern Intelligence")
    if FILTERED_DF is None:
        st.info("👈 Load and run fraud detection first.")
        st.stop()

    df = FILTERED_DF
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔗 Rule Co-occurrence", "🛒 Merchant Intelligence",
        "🃏 Card-Testing Detection", "⚡ Velocity Analytics"
    ])

    with tab1:
        section_header("Rule Co-occurrence Matrix")
        cooc = rule_cooccurrence_matrix(df)
        if not cooc.empty:
            st.plotly_chart(cooccurrence_heatmap(cooc), use_container_width=True)
        section_header("Top Co-occurring Rule Pairs")
        pairs = top_cooccurrence_pairs(df)
        if not pairs.empty:
            st.dataframe(pairs, use_container_width=True)
        section_header("Fraud Signature Patterns")
        sigs = fraud_signature_patterns(df)
        if not sigs.empty:
            st.plotly_chart(bar_chart(sigs.head(15), x="Signature", y="Occurrences",
                                      title="Common Fraud Rule Signatures",
                                      colors=["#FFA500"], orientation="h"), use_container_width=True)
            st.dataframe(sigs, use_container_width=True)
        else:
            st.info("No multi-rule signature patterns detected in this dataset.")

    with tab2:
        section_header("Merchant Fraud Network Analysis")
        merch_net = merchant_fraud_network(df)
        if not merch_net.empty:
            high_risk_m = merch_net[merch_net["Network_Risk"] == "HIGH"]
            show_kpi_row([
                ("Total Merchants",        f"{len(merch_net):,}",             ""),
                ("HIGH Risk Merchants",    f"{len(high_risk_m):,}",           "kpi-red"),
                ("Max Unique Victims",     f"{int(merch_net['Unique_Fraud_Customers'].max()):,}", "kpi-red"),
                ("Max Fraud Rate",         f"{merch_net['Fraud_Rate_%'].max():.1f}%", "kpi-amber"),
            ])
            st.markdown("<br>", unsafe_allow_html=True)
            st.plotly_chart(bar_chart(merch_net.head(15), x="Merchant_Name", y="Unique_Fraud_Customers",
                                      title="Top Merchants by Unique Fraud Victims",
                                      colors=["#FF4B4B"], orientation="h"), use_container_width=True)
            st.dataframe(merch_net.head(50), use_container_width=True)
        section_header("Merchant Risk Profile")
        merch_risk = merchant_risk_profile(df)
        if not merch_risk.empty:
            st.dataframe(merch_risk.head(50), use_container_width=True)

    with tab3:
        section_header("Card-Testing / Progressive Amount Detection")
        st.info("Flags customers with monotonically increasing transaction amounts (3+ consecutive) within a single day — a known card-testing fraud pattern.")
        with st.spinner("Scanning for progressive amount patterns..."):
            prog_df = progressive_amount_detection(df)
        if not prog_df.empty:
            st.warning(f"**{prog_df['Customer_ID'].nunique():,}** customers flagged with progressive amount patterns.")
            show_cols = ["Transaction_ID", "Customer_ID", "Transaction_Date", "Transaction_Amount",
                         "Transaction_Type", "Merchant_Name", "Pattern", "Sequence_Len"]
            st.dataframe(prog_df[[c for c in show_cols if c in prog_df.columns]].head(200), use_container_width=True)
        else:
            st.success("No progressive amount patterns detected.")

    with tab4:
        section_header("Customer Transaction Velocity Analysis")
        st.info("High velocity (transactions per day) may indicate automated fraud tools or account takeover.")
        with st.spinner("Computing velocity metrics..."):
            vel_df = velocity_metrics(df)
        if not vel_df.empty:
            anomalous = vel_df[vel_df["Velocity_Anomaly"] == True]
            show_kpi_row([
                ("Total Customers",        f"{len(vel_df):,}",                        ""),
                ("Velocity Anomalies",     f"{len(anomalous):,}",                     "kpi-red"),
                ("Avg Txns/Day (All)",     f"{vel_df['Avg_Txns_per_Day'].mean():.2f}",""),
                ("Peak Txns/Day (Max)",    f"{int(vel_df['Peak_Txns_per_Day'].max()):,}", "kpi-amber"),
                ("Min Gap Minutes (Min)",  f"{vel_df['Min_Gap_Minutes'].min():.1f}",  "kpi-amber"),
            ])
            st.markdown("<br>", unsafe_allow_html=True)
            st.plotly_chart(bar_chart(vel_df.head(20), x="Customer_ID", y="Avg_Txns_per_Day",
                                      title="Top 20 Customers by Daily Transaction Velocity",
                                      colors=["#1E90FF"]), use_container_width=True)
            st.dataframe(anomalous.head(100), use_container_width=True)
        else:
            st.info("No velocity data available.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: FRAUD SOLUTIONS & PREVENTION
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "🛡️ Fraud Solutions & Prevention":
    st.title("🛡️ Fraud Solution & Prevention Recommendation Engine")
    st.info("⚠️ This is an **analytical decision-support system**. No real banking operations are performed.")
    if FILTERED_DF is None:
        st.info("👈 Load and run fraud detection first.")
        st.stop()

    df = FILTERED_DF
    sol_df = st.session_state.solutions_df

    tab1, tab2 = st.tabs(["📋 Solution Table", "🔍 Transaction-Level Recommendations"])

    with tab1:
        if sol_df is None or sol_df.empty:
            sol_df = build_solution_table(df)
        if not sol_df.empty:
            section_header("All Recommended Actions")
            show_kpi_row([
                ("Total Recommendations", f"{len(sol_df):,}",                              ""),
                ("HIGH Priority",         f"{(sol_df['Priority']=='HIGH').sum():,}",       "kpi-red"),
                ("MEDIUM Priority",       f"{(sol_df['Priority']=='MEDIUM').sum():,}",     "kpi-amber"),
                ("Unique Scenarios",      f"{sol_df['Fraud_Scenario'].nunique()}",          ""),
                ("Customers Affected",    f"{sol_df['Customer_ID'].nunique():,}",           "kpi-amber"),
            ])
            st.markdown("<br>", unsafe_allow_html=True)
            # Colour priority
            priority_filter = st.selectbox("Filter by Priority", ["All", "HIGH", "MEDIUM", "LOW"])
            view_df = sol_df if priority_filter == "All" else sol_df[sol_df["Priority"] == priority_filter]
            st.dataframe(view_df, use_container_width=True)
        else:
            st.info("No suspicious / fraud transactions found in filtered data.")

    with tab2:
        txn_id = st.text_input("Enter Transaction ID for Detailed Recommendations", placeholder="TXN0000001")
        if txn_id:
            row = df[df["Transaction_ID"] == txn_id]
            if row.empty:
                st.warning(f"Transaction **{txn_id}** not found in filtered data.")
            else:
                row = row.iloc[0]
                recs = get_recommendations(row)
                if not recs:
                    st.success(f"✅ Transaction **{txn_id}** — No fraud rules triggered. Classified as **{row.get('Detection_Category','Genuine')}**.")
                else:
                    st.markdown(f"**Transaction:** {txn_id} | **Customer:** {row.get('Customer_ID','')} | **Amount:** {fmt_inr(row.get('Transaction_Amount',0))} | **Category:** {row.get('Detection_Category','')}")
                    for rec in recs:
                        level = "high" if rec["priority"] == "HIGH" else "medium"
                        with st.expander(f"🚨 {rec['scenario']} — {rec['priority']} PRIORITY"):
                            st.markdown(f"**Department:** {rec['department']}")
                            st.markdown("**Recommended Actions:**")
                            for act in rec["actions"]:
                                st.markdown(f"- {act}")

    # Prevention best practices
    section_header("General Fraud Prevention Guidelines")
    with st.expander("📌 Bank-Level Prevention Recommendations"):
        st.markdown("""
**Transaction Monitoring**
- Implement real-time transaction monitoring with configurable rule thresholds.
- Set daily transaction limits by channel and customer segment.
- Enable velocity checks for high-value and international transactions.

**Customer Authentication**
- Enforce multi-factor authentication for transactions above defined thresholds.
- Use OTP verification for new device logins and location changes.
- Implement biometric verification for mobile banking.

**Device & Network Security**
- Monitor for device-sharing across multiple unrelated accounts.
- Flag suspicious IP addresses and VPN/proxy usage.
- Maintain a device fingerprint registry.

**Staff & Process**
- Train fraud investigation teams on latest patterns.
- Establish a 24×7 fraud monitoring centre.
- Maintain clear escalation procedures and SLA for case resolution.

**Customer Education**
- Regularly communicate fraud awareness to customers.
- Educate customers about phishing, social engineering and OTP sharing risks.
- Provide easy-to-use fraud reporting channels.
        """)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: FRAUD CASE MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📋 Fraud Case Management":
    st.title("📋 Fraud Case Management System")
    if st.session_state.cases_df is None:
        st.info("👈 Run fraud detection first (Data Management → Run Fraud Detection).")
        st.stop()

    cases_df = st.session_state.cases_df

    # ── Summary ───────────────────────────────────────────────────────────────
    stats = case_summary_stats(cases_df)
    section_header("Case Registry Overview")
    show_kpi_row([
        ("Total Cases",    f"{stats.get('total_cases',0):,}",   ""),
        ("Open Cases",     f"{stats.get('open_cases',0):,}",    "kpi-amber"),
        ("HIGH Priority",  f"{stats.get('high_priority',0):,}", "kpi-red"),
        ("New Cases",      f"{stats.get('by_status',{}).get('New',0):,}", "kpi-amber"),
        ("Resolved",       f"{stats.get('by_status',{}).get('Resolved',0):,}", "kpi-green"),
    ])
    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["🔍 Search & Filter", "✏️ Update Case Status"])

    with tab1:
        col1, col2, col3, col4 = st.columns(4)
        f_txn   = col1.text_input("Transaction ID",   placeholder="TXN...", key="cf_txn")
        f_cust  = col2.text_input("Customer ID",      placeholder="CUST...", key="cf_cust")
        f_city  = col3.text_input("City",             placeholder="City...", key="cf_city")
        f_state = col4.text_input("State",            placeholder="State...", key="cf_state")
        col5, col6 = st.columns(2)
        f_cat  = col5.selectbox("Category", ["", "Confirmed Fraud", "Suspicious"], key="cf_cat")
        f_stat = col6.selectbox("Status",   [""] + STATUS_OPTIONS, key="cf_stat")

        filtered_cases = filter_cases(cases_df, f_txn, f_cust, f_city, f_state, f_cat, f_stat)
        st.markdown(f"**{len(filtered_cases):,}** cases matching filters")
        st.dataframe(filtered_cases, use_container_width=True)

    with tab2:
        case_id_input  = st.text_input("Case ID to Update", placeholder="CASE000001")
        new_status     = st.selectbox("New Status", STATUS_OPTIONS)
        notes          = st.text_area("Investigation Notes")
        if st.button("💾 Update Case", type="primary"):
            if case_id_input:
                st.session_state.cases_df = update_case_status(st.session_state.cases_df, case_id_input, new_status, notes)
                st.success(f"✅ Case **{case_id_input}** updated to **{new_status}**.")
                st.rerun()
            else:
                st.warning("Please enter a Case ID.")

        section_header("Case Status Distribution")
        status_counts = cases_df["Investigation_Status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Count"]
        col1, col2 = st.columns(2)
        col1.plotly_chart(pie_chart(status_counts["Count"].tolist(), status_counts["Status"].tolist(),
                                    "Cases by Status"), use_container_width=True)
        prio_counts = cases_df["Priority"].value_counts().reset_index()
        prio_counts.columns = ["Priority", "Count"]
        col2.plotly_chart(pie_chart(prio_counts["Count"].tolist(), prio_counts["Priority"].tolist(),
                                    "Cases by Priority",
                                    colors=["#FF4B4B", "#FFA500", "#00C49F"]), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: REPORTS & DOWNLOADS
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "📥 Reports & Downloads":
    st.title("📥 Reports & Downloads")
    if FILTERED_DF is None:
        st.info("👈 Load and run fraud detection first.")
        st.stop()

    df  = FILTERED_DF
    fil = ACTIVE_FILTERS

    section_header("Generate & Download Reports")
    st.markdown("All reports include applied filter metadata and are generated from the currently filtered dataset.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 📄 Transaction Reports")
        if st.button("📥 Full Transaction Report (Excel)", use_container_width=True):
            st.download_button("⬇️ Download", full_transaction_report(df, fil),
                               "full_transaction_report.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        if st.button("🔴 Confirmed Fraud Report (Excel)", use_container_width=True):
            st.download_button("⬇️ Download", fraud_report(df, fil),
                               "confirmed_fraud_report.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        if st.button("🟡 Suspicious Transactions (Excel)", use_container_width=True):
            st.download_button("⬇️ Download", suspicious_report(df, fil),
                               "suspicious_transactions_report.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.markdown("#### CSV Downloads")
        st.download_button("⬇️ Transactions CSV", to_csv_bytes(df), "transactions.csv", "text/csv", use_container_width=True)
        fraud_only = df[df["Detection_Category"] == "Confirmed Fraud"] if "Detection_Category" in df.columns else df[df["Fraud_Status"] == "Fraud"]
        st.download_button("⬇️ Fraud Only CSV", to_csv_bytes(fraud_only), "fraud_transactions.csv", "text/csv", use_container_width=True)

    with col2:
        st.markdown("#### 💸 Financial & Geographical Reports")
        mdf = monthly_loss(df)
        if st.button("💸 Fraud Loss Report (Excel)", use_container_width=True):
            st.download_button("⬇️ Download", fraud_loss_report(df, mdf, fil),
                               "fraud_loss_report.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        state_df = state_summary(df)
        if st.button("🗺️ State-wise Report (Excel)", use_container_width=True):
            st.download_button("⬇️ Download", state_report(state_df, fil),
                               "state_fraud_report.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        city_df = city_summary(df)
        if st.button("🏙️ City-wise Report (Excel)", use_container_width=True):
            st.download_button("⬇️ Download", city_report(city_df, fil),
                               "city_fraud_report.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        area_df = area_summary(df)
        if st.button("📍 Area-wise Report (Excel)", use_container_width=True):
            st.download_button("⬇️ Download", area_report(area_df, fil),
                               "area_fraud_report.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    with col3:
        st.markdown("#### 👤 Customer & Recovery Reports")
        cust_df = customer_summary(df)
        if st.button("👤 Customer Fraud Report (Excel)", use_container_width=True):
            st.download_button("⬇️ Download", customer_report(cust_df, fil),
                               "customer_fraud_report.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        if st.button("🔄 Recovery Report (Excel)", use_container_width=True):
            st.download_button("⬇️ Download", recovery_report(df, fil),
                               "recovery_report.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        if st.button("📅 Monthly Trend Report (Excel)", use_container_width=True):
            st.download_button("⬇️ Download", monthly_trend_report(mdf, fil),
                               "monthly_trend_report.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        if st.session_state.cases_df is not None:
            if st.button("📋 Investigation Report (Excel)", use_container_width=True):
                st.download_button("⬇️ Download", investigation_report(st.session_state.cases_df, fil),
                                   "investigation_report.xlsx",
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        st.markdown("#### 📊 Management Summary")
        losses = compute_loss_metrics(df)
        if st.button("📊 Management Summary (Excel)", use_container_width=True, type="primary"):
            st.download_button("⬇️ Download", management_summary(losses, state_df, mdf),
                               "management_summary.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    # Applied filters summary
    section_header("Applied Filters Summary")
    for k, v in ACTIVE_FILTERS.items():
        st.markdown(f"- **{k}:** {v}")


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; color:#57606a; font-size:12px; padding:20px 0 10px; border-top:1px solid #1e3251; margin-top:30px;'>
    Bank Fraud Detection &amp; Transaction Analytics System &nbsp;|&nbsp; Demo Platform &nbsp;|&nbsp; 
    Rule-Based Analytics Only &nbsp;|&nbsp; No Real Banking Operations &nbsp;|&nbsp;
    Built with Python • Streamlit • Pandas • NumPy • Plotly
</div>
""", unsafe_allow_html=True)
