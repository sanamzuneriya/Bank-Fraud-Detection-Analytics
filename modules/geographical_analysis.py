"""
geographical_analysis.py — state / city / area fraud intelligence.
Includes MOD-14 (urban/tier), MOD-15 (state growth rate), MOD-16 (Gini concentration).
"""

import pandas as pd
import numpy as np

METRO_CITIES = {"Mumbai", "Delhi", "New Delhi", "Bangalore", "Chennai", "Hyderabad", "Kolkata"}
TIER2_CITIES = {"Pune", "Ahmedabad", "Jaipur", "Lucknow", "Chandigarh", "Surat", "Vadodara",
                "Coimbatore", "Nagpur", "Noida", "Gurgaon", "Warangal", "Durgapur",
                "Mysore", "Hubli", "Madurai", "Jodhpur", "Kanpur", "Amritsar", "Ludhiana"}


def _fraud_df(df: pd.DataFrame) -> pd.DataFrame:
    if "Detection_Category" in df.columns:
        return df[df["Detection_Category"] == "Confirmed Fraud"]
    return df[df.get("Fraud_Status", pd.Series()) == "Fraud"]


def state_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "State" not in df.columns:
        return pd.DataFrame()
    fdf   = _fraud_df(df)
    total = df.groupby("State").agg(
        Total_Txns   = ("Transaction_ID", "count"),
        Total_Amount = ("Transaction_Amount", "sum"),
    )
    fraud = fdf.groupby("State").agg(
        Fraud_Cases  = ("Transaction_ID", "count"),
        Fraud_Amount = ("Transaction_Amount", "sum"),
        Recovered    = ("Recovered_Amount", "sum"),
    )
    result = total.join(fraud, how="left").fillna(0).reset_index()
    result["Fraud_Cases"]  = result["Fraud_Cases"].astype(int)
    result["Fraud_Rate_%"] = (result["Fraud_Cases"] / result["Total_Txns"] * 100).round(2)
    result["Net_Loss"]     = result["Fraud_Amount"] - result["Recovered"]
    return result.sort_values("Fraud_Cases", ascending=False)


def city_summary(df: pd.DataFrame, state: str | None = None) -> pd.DataFrame:
    if "City" not in df.columns:
        return pd.DataFrame()
    if state:
        df = df[df["State"] == state]
    fdf   = _fraud_df(df)
    total = df.groupby(["State", "City"]).agg(
        Total_Txns   = ("Transaction_ID", "count"),
        Total_Amount = ("Transaction_Amount", "sum"),
    )
    fraud = fdf.groupby(["State", "City"]).agg(
        Fraud_Cases  = ("Transaction_ID", "count"),
        Fraud_Amount = ("Transaction_Amount", "sum"),
        Recovered    = ("Recovered_Amount", "sum"),
    )
    result = total.join(fraud, how="left").fillna(0).reset_index()
    result["Fraud_Cases"]  = result["Fraud_Cases"].astype(int)
    result["Fraud_Rate_%"] = (result["Fraud_Cases"] / result["Total_Txns"] * 100).round(2)
    result["Net_Loss"]     = result["Fraud_Amount"] - result["Recovered"]
    return result.sort_values("Fraud_Cases", ascending=False)


def area_summary(df: pd.DataFrame, city: str | None = None) -> pd.DataFrame:
    if "Area" not in df.columns:
        return pd.DataFrame()
    if city:
        df = df[df["City"] == city]
    fdf   = _fraud_df(df)
    total = df.groupby(["State", "City", "Area"]).agg(
        Total_Txns   = ("Transaction_ID", "count"),
        Total_Amount = ("Transaction_Amount", "sum"),
    )
    fraud = fdf.groupby(["State", "City", "Area"]).agg(
        Fraud_Cases  = ("Transaction_ID", "count"),
        Fraud_Amount = ("Transaction_Amount", "sum"),
        Recovered    = ("Recovered_Amount", "sum"),
    )
    result = total.join(fraud, how="left").fillna(0).reset_index()
    result["Fraud_Cases"]  = result["Fraud_Cases"].astype(int)
    result["Fraud_Rate_%"] = (result["Fraud_Cases"] / result["Total_Txns"] * 100).round(2)
    result["Net_Loss"]     = result["Fraud_Amount"] - result["Recovered"]
    return result.sort_values("Fraud_Amount", ascending=False)


def top_fraud_locations(df: pd.DataFrame, n: int = 10, by: str = "Fraud_Cases") -> pd.DataFrame:
    summary = city_summary(df)
    if summary.empty:
        return pd.DataFrame()
    return summary.nlargest(n, by).reset_index(drop=True)


def geo_fraud_percentage(df: pd.DataFrame) -> pd.DataFrame:
    summary     = state_summary(df)
    total_fraud = summary["Fraud_Cases"].sum()
    summary["Geo_Fraud_%"] = (summary["Fraud_Cases"] / total_fraud * 100).round(2) if total_fraud > 0 else 0.0
    return summary


def hotspot_analysis(df: pd.DataFrame) -> pd.DataFrame:
    area = area_summary(df)
    if area.empty:
        return pd.DataFrame()
    fc_thresh = area["Fraud_Cases"].quantile(0.75)
    fa_thresh = area["Fraud_Amount"].quantile(0.75)
    hotspots  = area[(area["Fraud_Cases"] >= fc_thresh) & (area["Fraud_Amount"] >= fa_thresh)]
    return hotspots.sort_values("Fraud_Amount", ascending=False).head(20).reset_index(drop=True)


# ── MOD-14: Urban vs. Tier-2 vs. Tier-3 Analysis ─────────────────────────────

def urban_tier_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    MOD-14: Classify cities into Metro/Tier-2/Tier-3 and compare fraud metrics per tier.
    """
    if "City" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    df["City_Tier"] = df["City"].apply(
        lambda c: "Metro (Tier-1)" if c in METRO_CITIES
        else ("Tier-2" if c in TIER2_CITIES else "Tier-3")
    )
    fdf = _fraud_df(df)
    total = df.groupby("City_Tier").agg(
        Total_Txns   = ("Transaction_ID", "count"),
        Total_Amount = ("Transaction_Amount", "sum"),
    )
    fraud = fdf.groupby("City_Tier").agg(
        Fraud_Cases  = ("Transaction_ID", "count"),
        Fraud_Amount = ("Transaction_Amount", "sum"),
        Avg_Fraud    = ("Transaction_Amount", "mean"),
        Recovered    = ("Recovered_Amount", "sum"),
    )
    result = total.join(fraud, how="left").fillna(0).reset_index()
    result["Fraud_Rate_%"]    = (result["Fraud_Cases"] / result["Total_Txns"] * 100).round(2)
    result["Recovery_Rate_%"] = (result["Recovered"] / result["Fraud_Amount"].replace(0, np.nan) * 100).round(2).fillna(0)
    result["Net_Loss"]        = result["Fraud_Amount"] - result["Recovered"]
    return result.sort_values("Fraud_Rate_%", ascending=False)


# ── MOD-15: State Fraud Growth Rate ──────────────────────────────────────────

def state_fraud_growth(df: pd.DataFrame) -> pd.DataFrame:
    """
    MOD-15: Compare fraud cases in first half vs. second half of the date range per state.
    Returns growth rate % per state.
    """
    if "Transaction_Date" not in df.columns or "State" not in df.columns:
        return pd.DataFrame()
    fdf        = _fraud_df(df)
    if fdf.empty:
        return pd.DataFrame()
    median_date = fdf["Transaction_Date"].median()
    h1 = fdf[fdf["Transaction_Date"] <  median_date].groupby("State")["Transaction_ID"].count().rename("H1_Cases")
    h2 = fdf[fdf["Transaction_Date"] >= median_date].groupby("State")["Transaction_ID"].count().rename("H2_Cases")
    result = pd.concat([h1, h2], axis=1).fillna(0).reset_index()
    result["Growth_Rate_%"] = ((result["H2_Cases"] - result["H1_Cases"]) / result["H1_Cases"].replace(0, np.nan) * 100).round(2).fillna(0)
    result["Trend"]         = result["Growth_Rate_%"].apply(
        lambda x: "Increasing" if x > 10 else ("Decreasing" if x < -10 else "Stable")
    )
    return result.sort_values("Growth_Rate_%", ascending=False)


# ── MOD-16: Geographic Concentration Index (Gini) ────────────────────────────

def geographic_concentration(df: pd.DataFrame) -> dict:
    """
    MOD-16: Gini coefficient measuring geographic concentration of fraud losses.
    0 = evenly distributed, 1 = all losses in one state.
    """
    summary = state_summary(df)
    if summary.empty or summary["Fraud_Amount"].sum() == 0:
        return {"gini": 0.0, "interpretation": "No fraud data"}

    losses = summary["Fraud_Amount"].sort_values().values
    n      = len(losses)
    if n == 0:
        return {"gini": 0.0, "interpretation": "No data"}

    # Gini via Lorenz curve area
    cum_losses = np.cumsum(losses)
    total      = cum_losses[-1]
    # Area under Lorenz curve
    lorenz_area = float(np.trapezoid(cum_losses / total, np.arange(1, n + 1) / n) if hasattr(np, 'trapezoid') else np.trapz(cum_losses / total, np.arange(1, n + 1) / n))
    gini        = round(1 - 2 * lorenz_area, 4)

    if gini < 0.3:
        interpretation = "Low concentration — losses spread across states"
    elif gini < 0.6:
        interpretation = "Moderate concentration — some states disproportionately affected"
    else:
        interpretation = "High concentration — losses concentrated in few states"

    # Lorenz curve DataFrame for plotting
    lorenz_df = pd.DataFrame({
        "Cumulative_States_%"  : np.arange(1, n + 1) / n * 100,
        "Cumulative_Loss_%"    : cum_losses / total * 100,
        "State"                : summary.sort_values("Fraud_Amount")["State"].values,
    })
    return {
        "gini"           : gini,
        "interpretation" : interpretation,
        "lorenz_df"      : lorenz_df,
    }
