"""
visualizations.py — reusable Plotly chart builders.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Colour palette ────────────────────────────────────────────────────────────
C_BLUE    = "#1E90FF"
C_RED     = "#FF4B4B"
C_GREEN   = "#00C49F"
C_AMBER   = "#FFA500"
C_PURPLE  = "#9370DB"
C_NAVY    = "#0D1B2A"
C_DARK    = "#1a2535"
C_GREY    = "#8899AA"
C_WHITE   = "#F4F7FC"

FRAUD_COLORS = {
    "Confirmed Fraud" : C_RED,
    "Suspicious"      : C_AMBER,
    "Genuine"         : C_GREEN,
}

_LAYOUT_DEFAULTS = dict(
    paper_bgcolor = C_NAVY,
    plot_bgcolor  = "#0d1f33",
    font          = dict(color=C_WHITE, family="Segoe UI, sans-serif", size=12),
    margin        = dict(l=50, r=30, t=50, b=50),
)


def _base_layout(**kwargs) -> dict:
    d = dict(**_LAYOUT_DEFAULTS)
    d.update(kwargs)
    return d


def kpi_gauge(value: float, max_val: float, title: str, color: str = C_BLUE) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = value,
        title = {"text": title, "font": {"color": C_WHITE}},
        gauge = {
            "axis"      : {"range": [0, max_val], "tickcolor": C_WHITE},
            "bar"       : {"color": color},
            "bgcolor"   : "#1a2535",
            "bordercolor": C_GREY,
            "steps"     : [
                {"range": [0, max_val * 0.5], "color": "#1a2535"},
                {"range": [max_val * 0.5, max_val * 0.8], "color": "#253045"},
                {"range": [max_val * 0.8, max_val], "color": "#2d3f5f"},
            ],
        },
        number = {"font": {"color": C_WHITE}},
    ))
    fig.update_layout(**_base_layout(height=200))
    return fig


def bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str | list,
    title: str = "",
    colors: list | None = None,
    orientation: str = "v",
    barmode: str = "group",
) -> go.Figure:
    fig = go.Figure()
    ys  = [y] if isinstance(y, str) else y
    default_colors = [C_BLUE, C_RED, C_GREEN, C_AMBER, C_PURPLE]
    for i, col in enumerate(ys):
        clr = (colors[i] if colors and i < len(colors) else default_colors[i % len(default_colors)])
        fig.add_trace(go.Bar(
            x           = df[x] if orientation == "v" else df[col],
            y           = df[col] if orientation == "v" else df[x],
            name        = col,
            marker_color= clr,
            orientation = orientation,
        ))
    fig.update_layout(**_base_layout(title_text=title, barmode=barmode,
                                     xaxis=dict(tickangle=-30, gridcolor="#253045"),
                                     yaxis=dict(gridcolor="#253045")))
    return fig


def line_chart(
    df: pd.DataFrame,
    x: str,
    y: str | list,
    title: str = "",
    colors: list | None = None,
) -> go.Figure:
    fig = go.Figure()
    ys  = [y] if isinstance(y, str) else y
    default_colors = [C_BLUE, C_RED, C_GREEN, C_AMBER, C_PURPLE]
    for i, col in enumerate(ys):
        clr = (colors[i] if colors and i < len(colors) else default_colors[i % len(default_colors)])
        fig.add_trace(go.Scatter(
            x    = df[x],
            y    = df[col],
            mode = "lines+markers",
            name = col,
            line = dict(color=clr, width=2),
            marker = dict(size=4),
        ))
    fig.update_layout(**_base_layout(title_text=title,
                                     xaxis=dict(gridcolor="#253045"),
                                     yaxis=dict(gridcolor="#253045")))
    return fig


def pie_chart(values: list, labels: list, title: str = "", colors: list | None = None) -> go.Figure:
    clrs = colors or [C_BLUE, C_RED, C_GREEN, C_AMBER, C_PURPLE, C_GREY]
    fig  = go.Figure(go.Pie(
        labels    = labels,
        values    = values,
        hole      = 0.4,
        marker    = dict(colors=clrs, line=dict(color=C_NAVY, width=1.5)),
        textfont  = dict(color=C_WHITE),
    ))
    fig.update_layout(**_base_layout(title_text=title))
    return fig


def fraud_category_donut(confirmed: int, suspicious: int, genuine: int) -> go.Figure:
    return pie_chart(
        values = [confirmed, suspicious, genuine],
        labels = ["Confirmed Fraud", "Suspicious", "Genuine"],
        title  = "Transaction Classification",
        colors = [C_RED, C_AMBER, C_GREEN],
    )


def monthly_dual_axis(monthly_df: pd.DataFrame) -> go.Figure:
    """Bar for transaction count, line for fraud amount."""
    if monthly_df.empty:
        return go.Figure()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x    = monthly_df["YearMonth"],
        y    = monthly_df["Total_Txns"],
        name = "Total Transactions",
        marker_color = C_BLUE,
        opacity = 0.75,
    ), secondary_y=False)
    if "Fraud_Amount" in monthly_df.columns:
        fig.add_trace(go.Scatter(
            x    = monthly_df["YearMonth"],
            y    = monthly_df["Fraud_Amount"],
            mode = "lines+markers",
            name = "Fraud Amount (₹)",
            line = dict(color=C_RED, width=2),
        ), secondary_y=True)
    fig.update_layout(**_base_layout(title_text="Monthly Transaction & Fraud Trend",
                                     xaxis=dict(tickangle=-45, gridcolor="#253045")))
    fig.update_yaxes(title_text="Transaction Count", secondary_y=False, gridcolor="#253045")
    fig.update_yaxes(title_text="Fraud Amount (₹)",  secondary_y=True,  gridcolor="#253045")
    return fig


def geographic_bar(geo_df: pd.DataFrame, x_col: str, y_col: str = "Fraud_Cases",
                   title: str = "Geographic Fraud Distribution", top_n: int = 15) -> go.Figure:
    if geo_df.empty:
        return go.Figure()
    df_top = geo_df.nlargest(top_n, y_col)
    return bar_chart(df_top, x=x_col, y=y_col, title=title, colors=[C_RED], orientation="h")


def fraud_scatter_map(state_df: pd.DataFrame) -> go.Figure:
    """Choropleth-style scatter map for Indian states using approximate centroids."""
    # Approximate centroids for Indian states
    STATE_COORDS = {
        "Maharashtra"   : (19.75, 75.71),
        "Delhi"         : (28.70, 77.10),
        "Karnataka"     : (15.31, 75.71),
        "Tamil Nadu"    : (11.12, 78.66),
        "Telangana"     : (17.86, 79.09),
        "Gujarat"       : (22.26, 71.19),
        "Rajasthan"     : (27.02, 74.22),
        "West Bengal"   : (22.98, 87.85),
        "Uttar Pradesh" : (26.84, 80.94),
        "Punjab"        : (31.14, 75.34),
    }
    if state_df.empty or "State" not in state_df.columns:
        return go.Figure()

    lats, lons, texts, sizes, colors_val = [], [], [], [], []
    for _, row in state_df.iterrows():
        coords = STATE_COORDS.get(row["State"])
        if coords:
            lats.append(coords[0])
            lons.append(coords[1])
            texts.append(
                f"{row['State']}<br>Fraud Cases: {int(row.get('Fraud_Cases', 0))}"
                f"<br>Loss: ₹{row.get('Fraud_Amount', 0):,.0f}"
            )
            sizes.append(max(8, min(40, int(row.get("Fraud_Cases", 1)) // 5)))
            colors_val.append(float(row.get("Fraud_Cases", 0)))

    if not lats:
        return go.Figure()

    fig = go.Figure(go.Scattergeo(
        lat          = lats,
        lon          = lons,
        text         = texts,
        hoverinfo    = "text",
        marker       = dict(
            size     = sizes,
            color    = colors_val,
            colorscale = "Reds",
            showscale  = True,
            colorbar   = dict(title="Fraud Cases", tickfont=dict(color=C_WHITE)),
            line       = dict(width=1, color=C_WHITE),
        ),
    ))
    fig.update_geos(
        visible          = True,
        resolution       = 50,
        scope            = "asia",
        showcountries    = True,
        countrycolor     = C_GREY,
        showsubunits     = True,
        subunitcolor     = C_GREY,
        showland         = True,
        landcolor        = "#1a2535",
        showocean        = True,
        oceancolor       = C_NAVY,
        center           = dict(lat=22, lon=78),
        projection_scale = 3.5,
    )
    fig.update_layout(**_base_layout(title_text="India Fraud Hotspot Map", height=500))
    return fig


def recovery_waterfall(gross: float, recovered: float, net: float) -> go.Figure:
    fig = go.Figure(go.Waterfall(
        orientation  = "v",
        measure      = ["absolute", "relative", "total"],
        x            = ["Gross Fraud Loss", "Recovered Amount", "Net Financial Loss"],
        y            = [gross, -recovered, net],
        connector    = dict(line=dict(color=C_GREY)),
        decreasing   = dict(marker=dict(color=C_GREEN)),
        increasing   = dict(marker=dict(color=C_RED)),
        totals       = dict(marker=dict(color=C_AMBER)),
        text         = [f"₹{v:,.0f}" for v in [gross, recovered, net]],
        textposition = "outside",
        textfont     = dict(color=C_WHITE),
    ))
    fig.update_layout(**_base_layout(title_text="Financial Loss Waterfall", showlegend=False,
                                     yaxis=dict(gridcolor="#253045")))
    return fig


def heatmap_weekday_hour(df: pd.DataFrame) -> go.Figure:
    """Fraud transactions by weekday x hour."""
    if df.empty:
        return go.Figure()

    # Derive Hour when the cleaned column is absent
    if "Hour" in df.columns:
        hour_series = pd.to_numeric(df["Hour"], errors="coerce").fillna(0).astype(int)
    elif "Transaction_Time" in df.columns:
        hour_series = (
            df["Transaction_Time"].astype(str).str[:2]
            .str.extract(r"(\d+)")[0]
            .pipe(pd.to_numeric, errors="coerce")
            .fillna(0).astype(int)
        )
    elif "Transaction_Date" in df.columns:
        hour_series = pd.to_datetime(df["Transaction_Date"], errors="coerce").dt.hour.fillna(0).astype(int)
    else:
        return go.Figure()

    # Derive Day_of_Week when the cleaned column is absent
    if "Day_of_Week" in df.columns:
        dow_series = df["Day_of_Week"].astype(str)
    elif "Transaction_Date" in df.columns:
        dow_series = pd.to_datetime(df["Transaction_Date"], errors="coerce").dt.day_name().fillna("Unknown")
    else:
        return go.Figure()

    # Build a local copy with the needed columns
    work = df.copy()
    work["_hour"] = hour_series.values
    work["_dow"]  = dow_series.values

    fraud_df = work[work.get("Detection_Category", pd.Series()) == "Confirmed Fraud"] if "Detection_Category" in work.columns else work[work["Fraud_Status"] == "Fraud"]
    if fraud_df.empty:
        return go.Figure()

    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = fraud_df.groupby(["_dow", "_hour"])["Transaction_ID"].count().unstack(fill_value=0)
    pivot = pivot.reindex([d for d in order if d in pivot.index], fill_value=0)
    if pivot.empty:
        return go.Figure()

    fig = go.Figure(go.Heatmap(
        z         = pivot.values,
        x         = [f"{h:02d}:00" for h in pivot.columns],
        y         = pivot.index,
        colorscale= "Reds",
        colorbar  = dict(title="Fraud Count", tickfont=dict(color=C_WHITE)),
        hovertemplate = "Day: %{y}<br>Hour: %{x}<br>Fraud Cases: %{z}<extra></extra>",
    ))
    fig.update_layout(**_base_layout(title_text="Fraud Heatmap — Day of Week x Hour of Day",
                                     xaxis=dict(gridcolor="#253045"),
                                     yaxis=dict(gridcolor="#253045")))
    return fig


def channel_radar(channel_df: pd.DataFrame) -> go.Figure:
    if channel_df.empty:
        return go.Figure()
    fig = go.Figure()
    cats = channel_df["Transaction_Type"].tolist()
    vals = channel_df["Fraud_Rate_%"].tolist()
    cats.append(cats[0])  # close the loop
    vals.append(vals[0])
    fig.add_trace(go.Scatterpolar(
        r    = vals,
        theta= cats,
        fill = "toself",
        name = "Fraud Rate %",
        line = dict(color=C_RED),
    ))
    fig.update_layout(
        polar = dict(
            radialaxis = dict(visible=True, gridcolor=C_GREY),
            bgcolor    = "#0d1f33",
        ),
        **_base_layout(title_text="Channel Fraud Rate Radar"),
        showlegend=False,
    )
    return fig


# ── MOD-20: Moving Average Overlay Chart ─────────────────────────────────────

def moving_average_chart(daily_df: pd.DataFrame) -> go.Figure:
    """MOD-20: Raw daily fraud amounts + 7-day and 30-day MA overlay."""
    if daily_df.empty or "Date" not in daily_df.columns:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily_df["Date"], y=daily_df["Fraud_Amount"],
        mode="lines", name="Daily Fraud Amount",
        line=dict(color="#8899AA", width=1), opacity=0.6,
    ))
    if "MA7_Fraud_Amount" in daily_df.columns:
        fig.add_trace(go.Scatter(
            x=daily_df["Date"], y=daily_df["MA7_Fraud_Amount"],
            mode="lines", name="7-Day MA",
            line=dict(color=C_AMBER, width=2),
        ))
    if "MA30_Fraud_Amount" in daily_df.columns:
        fig.add_trace(go.Scatter(
            x=daily_df["Date"], y=daily_df["MA30_Fraud_Amount"],
            mode="lines", name="30-Day MA",
            line=dict(color=C_RED, width=2.5),
        ))
    fig.update_layout(**_base_layout(
        title_text="Daily Fraud Amount with Moving Averages",
        xaxis=dict(gridcolor="#253045"),
        yaxis=dict(gridcolor="#253045", title="Fraud Amount (Rs)"),
    ))
    return fig


# ── MOD-21: Benford's Law Bar Chart ──────────────────────────────────────────

def benford_chart(benford_df: pd.DataFrame, mad: float = 0.0, conformance: str = "") -> go.Figure:
    """MOD-21: Grouped bar chart — Observed vs. Expected first-digit distribution."""
    if benford_df.empty:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=benford_df["Digit"].astype(str), y=benford_df["Expected_%"],
        name="Expected (Benford)", marker_color=C_GREY, opacity=0.75,
    ))
    fig.add_trace(go.Bar(
        x=benford_df["Digit"].astype(str), y=benford_df["Observed_%"],
        name="Observed", marker_color=C_BLUE,
    ))
    annotation = f"MAD: {mad} | {conformance}" if mad else ""
    fig.update_layout(**_base_layout(
        title_text=f"Benford's Law Analysis  {annotation}",
        barmode="group",
        xaxis=dict(title="First Digit", gridcolor="#253045"),
        yaxis=dict(title="Frequency (%)", gridcolor="#253045"),
    ))
    return fig


# ── MOD-22: Pareto Cumulative Loss Chart ─────────────────────────────────────

def pareto_chart(pareto_df: pd.DataFrame) -> go.Figure:
    """MOD-22: Individual fraud amounts (bars) + cumulative loss % (line)."""
    if pareto_df.empty:
        return go.Figure()
    from plotly.subplots import make_subplots as _msp
    fig = _msp(specs=[[{"secondary_y": True}]])
    top50 = pareto_df.head(50)
    fig.add_trace(go.Bar(
        x=top50["Transaction_Rank"].astype(str),
        y=top50["Transaction_Amount"],
        name="Fraud Amount (Rs)",
        marker_color=C_RED, opacity=0.8,
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=pareto_df["Transaction_Rank"].astype(str),
        y=pareto_df["Cumulative_Loss_%"],
        mode="lines", name="Cumulative Loss %",
        line=dict(color=C_AMBER, width=2),
    ), secondary_y=True)
    fig.update_layout(**_base_layout(title_text="Pareto Analysis — Fraud Loss Concentration"))
    fig.update_yaxes(title_text="Transaction Amount (Rs)", secondary_y=False, gridcolor="#253045")
    fig.update_yaxes(title_text="Cumulative Loss %", secondary_y=True, gridcolor="#253045", range=[0, 105])
    return fig


# ── MOD-23: Rule Co-occurrence Heatmap ───────────────────────────────────────

def cooccurrence_heatmap(cooccurrence_df: pd.DataFrame) -> go.Figure:
    """MOD-23: NxN rule co-occurrence matrix as a colour-coded heatmap."""
    if cooccurrence_df.empty:
        return go.Figure()
    labels = cooccurrence_df.index.tolist()
    fig    = go.Figure(go.Heatmap(
        z         = cooccurrence_df.values,
        x         = labels,
        y         = labels,
        colorscale= "Reds",
        colorbar  = dict(title="Co-occurrences", tickfont=dict(color=C_WHITE)),
        hovertemplate = "Rule A: %{y}<br>Rule B: %{x}<br>Co-occurrences: %{z}<extra></extra>",
    ))
    fig.update_layout(**_base_layout(
        title_text="Rule Co-occurrence Matrix",
        xaxis=dict(tickangle=-45, gridcolor="#253045"),
        yaxis=dict(gridcolor="#253045"),
        height=500,
    ))
    return fig


# ── MOD-24: RFM Scatter Plot ──────────────────────────────────────────────────

def rfm_scatter(rfm_df: pd.DataFrame) -> go.Figure:
    """MOD-24: Frequency x Monetary scatter, bubble size = Recency score, colour = segment."""
    if rfm_df.empty:
        return go.Figure()
    segment_colors = {
        "Premium High-Exposure" : C_RED,
        "Active Mid-Risk"       : C_AMBER,
        "Moderate Activity"     : C_BLUE,
        "Low Activity"          : C_GREY,
        "Dormant / Inactive"    : C_PURPLE,
    }
    fig = go.Figure()
    for seg, color in segment_colors.items():
        sub = rfm_df[rfm_df["RFM_Segment"] == seg]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x    = sub["Frequency"],
            y    = sub["Monetary"],
            mode = "markers",
            name = seg,
            marker = dict(
                size   = sub["R_Score"] * 4 + 4,
                color  = color,
                opacity= 0.75,
                line   = dict(width=0.5, color=C_WHITE),
            ),
            text = sub["Customer_ID"],
            hovertemplate = "Customer: %{text}<br>Frequency: %{x}<br>Monetary: %{y:,.0f}<extra></extra>",
        ))
    fig.update_layout(**_base_layout(
        title_text="RFM Customer Segmentation",
        xaxis=dict(title="Transaction Frequency", gridcolor="#253045"),
        yaxis=dict(title="Total Monetary (Rs)", gridcolor="#253045"),
    ))
    return fig


# ── MOD-25: QoQ Grouped Bar Chart ────────────────────────────────────────────

def quarterly_comparison_chart(qoq_df: pd.DataFrame) -> go.Figure:
    """MOD-25: Quarterly fraud amounts grouped by quarter label."""
    if qoq_df.empty or "YearQ" not in qoq_df.columns:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=qoq_df["YearQ"], y=qoq_df["Fraud_Amount"],
        name="Fraud Amount (Rs)", marker_color=C_RED,
    ))
    fig.add_trace(go.Bar(
        x=qoq_df["YearQ"], y=qoq_df["Recovered"],
        name="Recovered (Rs)", marker_color=C_GREEN,
    ))
    if "QoQ_Amount_%" in qoq_df.columns:
        fig.add_trace(go.Scatter(
            x=qoq_df["YearQ"], y=qoq_df["QoQ_Amount_%"],
            mode="lines+markers", name="QoQ Change %",
            line=dict(color=C_AMBER, width=2),
            yaxis="y2",
        ))
        fig.update_layout(
            yaxis2=dict(
                overlaying="y", side="right",
                title="QoQ Change %",
                tickfont=dict(color=C_WHITE),
                gridcolor="#253045",
            )
        )
    fig.update_layout(**_base_layout(
        title_text="Quarterly Fraud vs Recovery (QoQ)",
        barmode="group",
        xaxis=dict(tickangle=-30, gridcolor="#253045"),
        yaxis=dict(gridcolor="#253045"),
    ))
    return fig


# ── Lorenz Curve Chart ────────────────────────────────────────────────────────

def lorenz_curve_chart(lorenz_df: pd.DataFrame, gini: float = 0.0) -> go.Figure:
    """Plot Lorenz curve for geographic fraud loss concentration."""
    if lorenz_df.empty:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0] + lorenz_df["Cumulative_States_%"].tolist(),
        y=[0] + lorenz_df["Cumulative_Loss_%"].tolist(),
        mode="lines+markers", name=f"Lorenz Curve (Gini={gini})",
        line=dict(color=C_RED, width=2),
    ))
    fig.add_trace(go.Scatter(
        x=[0, 100], y=[0, 100],
        mode="lines", name="Perfect Equality",
        line=dict(color=C_GREY, width=1, dash="dash"),
    ))
    fig.update_layout(**_base_layout(
        title_text=f"Lorenz Curve — Geographic Fraud Concentration (Gini={gini})",
        xaxis=dict(title="Cumulative States %", gridcolor="#253045"),
        yaxis=dict(title="Cumulative Fraud Loss %", gridcolor="#253045"),
    ))
    return fig
