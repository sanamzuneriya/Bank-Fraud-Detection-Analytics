# DATA ANALYTICS & STATISTICS MODIFICATION PLAN

## Bank Fraud Detection and Transaction Analytics System

**Document Version:** 1.0  
**Project:** Bank Fraud Detection & Transaction Analytics System  
**Scope:** Pure Data Analytics and Statistics Enhancement (No Machine Learning)  
**Technology Stack:** Python · Pandas · NumPy · Streamlit · Plotly  

---

## TABLE OF CONTENTS

1. [Executive Summary](#1-executive-summary)
2. [Current System Audit](#2-current-system-audit)
3. [Dataset Column Reference](#3-dataset-column-reference)
4. [Current Statistics Inventory](#4-current-statistics-inventory)
5. [Identified Analytical Gaps](#5-identified-analytical-gaps)
6. [Modification Plan — Module by Module](#6-modification-plan--module-by-module)
   - [6.1 data_cleaning.py](#61-data_cleaningpy)
   - [6.2 fraud_detection.py](#62-fraud_detectionpy)
   - [6.3 transaction_analytics.py](#63-transaction_analyticspy)
   - [6.4 fraud_loss_analysis.py](#64-fraud_loss_analysispy)
   - [6.5 geographical_analysis.py](#65-geographical_analysispy)
   - [6.6 customer_analysis.py](#66-customer_analysispy)
   - [6.7 visualizations.py](#67-visualizationspy)
   - [6.8 report_generation.py](#68-report_generationpy)
   - [6.9 New Module: statistical_analysis.py](#69-new-module-statistical_analysispy)
   - [6.10 New Module: pattern_intelligence.py](#610-new-module-pattern_intelligencepy)
   - [6.11 app.py — Dashboard Enhancements](#611-apppy--dashboard-enhancements)
7. [Analytics Formulas Reference](#7-analytics-formulas-reference)
8. [New Dashboard Pages](#8-new-dashboard-pages)
9. [Implementation Priority Matrix](#9-implementation-priority-matrix)
10. [File Modification Summary](#10-file-modification-summary)

---

## 1. EXECUTIVE SUMMARY

The existing Bank Fraud Detection & Transaction Analytics System is a well-structured
rule-based platform covering 12 fraud detection rules, financial loss calculation,
geographical analysis, and customer-level summaries. It currently applies standard
descriptive statistics (mean, median, standard deviation, IQR) and rule-based business logic.

This modification plan identifies **48 specific enhancements** across **9 existing modules**
and **2 new modules**, all using only pure data analytics and statistical methods.
No machine learning, neural networks, or classification models are involved.

### Key Enhancement Categories

| Category | Enhancements | Impact |
|---|---|---|
| Statistical Depth | 12 | Richer insight from existing data |
| Temporal Analytics | 10 | Trend decomposition and seasonality |
| Customer Behavior | 8 | Baseline deviation and segmentation |
| Fraud Pattern Intelligence | 7 | Rule co-occurrence and signature analysis |
| Loss & Recovery Analytics | 5 | Financial exposure precision |
| Geographical Intelligence | 4 | Distance and hotspot depth |
| Operational Metrics | 2 | Rule performance and SLA tracking |
| **Total** | **48** | — |

---

## 2. CURRENT SYSTEM AUDIT

### 2.1 Existing Module Summary

| Module | Functions | Lines (approx.) | Current Analytics Coverage |
|---|---|---|---|
| `data_cleaning.py` | 3 | 141 | Missing values, IQR outliers, type checks, derived columns |
| `fraud_detection.py` | 7 | 245 | 12 rules, 3-sigma spike, shared device, rapid transactions |
| `transaction_analytics.py` | 9 | 160 | Channel summary, temporal distributions, amount stats |
| `fraud_loss_analysis.py` | 6 | 115 | Daily/weekly/monthly/yearly losses, recovery breakdown |
| `geographical_analysis.py` | 7 | 99 | State/city/area fraud, hotspot detection (Q3 threshold) |
| `customer_analysis.py` | 5 | 97 | Per-customer fraud summary, timeline, high-risk filter |
| `fraud_solutions.py` | 2 | 160 | 12 scenario rule-to-action mapping |
| `visualizations.py` | 14 | 308 | 11 chart types — gauge, bar, line, pie, map, heatmap, radar |
| `report_generation.py` | 14 | 99 | 11 Excel/CSV report types with metadata |

### 2.2 Current Statistics in Use

| Method | Function Location | Usage |
|---|---|---|
| Mean | `amount_statistics()`, `_flag_amount_spike()` | Central tendency; 3-sigma anomaly |
| Median | `run_cleaning_pipeline()`, `amount_statistics()` | Missing value fill; descriptive stat |
| Standard Deviation | `amount_statistics()`, `_flag_amount_spike()` | Spread; customer-level anomaly |
| IQR (Q3 - Q1) | `run_cleaning_pipeline()`, `amount_statistics()` | Outlier bounds at ±3×IQR |
| Quantiles (Q1, Q3) | `amount_statistics()` | Distribution quartiles |
| Count / Frequency | All groupby aggregations | Volume metrics |
| Sum | All financial aggregations | Total monetary values |
| Percentage | All summary modules | Rates and loss fractions |
| Mode (value_counts) | `customer_summary()` | Most frequent transaction channel |

### 2.3 What is Working Well

- 12-rule fraud detection engine covers all major banking fraud patterns
- Financial loss calculations (gross, net, recovery %) are accurate and transparent
- Geographic drill-down (state → city → area) is comprehensive
- Data cleaning pipeline is robust with before/after quality scoring
- Customer anonymisation with account masking is implemented

### 2.4 What is Missing (Summary)

- No temporal trend decomposition (seasonality, YoY, QoQ)
- No customer behavioral baseline beyond single 3-sigma check
- No Benford's Law or amount pattern statistical tests
- No rule co-occurrence and fraud signature analysis
- No recovery time and loss concentration metrics
- No distance-based geographical anomaly detection
- No composite risk scoring from multiple statistical signals
- No operational analytics (rule precision, false positive rate, SLA)

---

## 3. DATASET COLUMN REFERENCE

The 22 dataset columns used throughout all enhancements:

| # | Column | Type | Description |
|---|---|---|---|
| 1 | Transaction_ID | String | Unique transaction identifier |
| 2 | Customer_ID | String | Unique customer identifier |
| 3 | Account_ID | String | Unique account identifier (masked in display) |
| 4 | Transaction_Date | Datetime | Date of transaction (YYYY-MM-DD) |
| 5 | Transaction_Time | String | Time of transaction (HH:MM:SS) |
| 6 | Transaction_Amount | Float | Transaction value in INR |
| 7 | Transaction_Type | String | Channel: UPI, ATM, NEFT, Credit Card, etc. |
| 8 | Merchant_Name | String | Merchant or vendor name |
| 9 | Customer_Location | String | Customer's registered location (City, State) |
| 10 | Transaction_Location | String | Location where transaction occurred (City, State) |
| 11 | Area | String | Locality or area name |
| 12 | City | String | City name |
| 13 | State | String | State name |
| 14 | PIN_Code | String | Postal/PIN code |
| 15 | Transaction_Status | String | Success / Failed / Pending |
| 16 | Account_Balance | Float | Account balance at time of transaction |
| 17 | Device_ID | String | Device identifier |
| 18 | IP_Address | String | IP address used for transaction |
| 19 | Fraud_Status | String | Genuine / Fraud / Suspicious |
| 20 | Recovery_Status | String | Recovered / Partial Recovery / Unrecovered / N/A |
| 21 | Recovered_Amount | Float | Amount recovered in INR |
| 22 | Fraud_Reason | String | Reason for fraud classification |

**Derived Columns** (added by cleaning pipeline):

| Column | Derived From | Usage |
|---|---|---|
| Year | Transaction_Date | Yearly aggregations |
| Month | Transaction_Date | Monthly aggregations |
| Month_Name | Transaction_Date | Display label |
| Day_of_Week | Transaction_Date | Weekday patterns |
| Week_Number | Transaction_Date | Weekly aggregations |
| Hour | Transaction_Time | Hourly distributions |
| Time_Period | Hour | Late Night / Morning / Afternoon / Evening |
| Amount_Outlier_Flag | Transaction_Amount | 1 if outlier (3×IQR), 0 otherwise |

---

## 4. CURRENT STATISTICS INVENTORY

### 4.1 Descriptive Statistics Currently Applied

```
amount_statistics(df) returns:
  mean   = df["Transaction_Amount"].mean()
  median = df["Transaction_Amount"].median()
  std    = df["Transaction_Amount"].std()
  min    = df["Transaction_Amount"].min()
  max    = df["Transaction_Amount"].max()
  q1     = df["Transaction_Amount"].quantile(0.25)
  q3     = df["Transaction_Amount"].quantile(0.75)
  iqr    = q3 - q1
```

### 4.2 Outlier Detection Currently Applied

```
Cleaning pipeline (IQR method):
  lower_bound = Q1 - 3 × IQR
  upper_bound = Q3 + 3 × IQR
  Rows outside bounds → Amount_Outlier_Flag = 1

Fraud detection (Z-score per customer):
  z_threshold = mean + 3 × std  (per Customer_ID group)
  Rows above threshold → flag_amount_spike = True
```

### 4.3 Aggregation Methods Currently Applied

```
groupby("Transaction_Type").agg(count, sum)   → channel_summary()
groupby("YearMonth").agg(count, sum)           → monthly_trend()
groupby(date).agg(count, sum)                  → daily_trend()
groupby("Hour").agg(count)                     → hourly_distribution()
groupby("Day_of_Week").agg(count)              → weekday_distribution()
groupby("State").agg(count, sum)               → state_summary()
groupby("Customer_ID").agg(count, sum, mean)   → customer_summary()
```

---

## 5. IDENTIFIED ANALYTICAL GAPS

### 5.1 GAP-01 — No Temporal Trend Decomposition

**Current State:** Monthly fraud totals are shown as flat bar/line charts.  
**Gap:** No detection of acceleration/deceleration in fraud growth. No seasonality index.  
**Business Impact:** Management cannot distinguish a genuinely worsening fraud environment
from random fluctuation.

### 5.2 GAP-02 — No Customer Behavioral Baseline

**Current State:** Only a global 3-sigma check (amount > customer_mean + 3×std).  
**Gap:** No rolling baseline windows (7-day, 30-day, 90-day). No deviation score per transaction.  
**Business Impact:** Fast-moving fraud (account takeover during first 24 hours) goes undetected.

### 5.3 GAP-03 — No Benford's Law Analysis

**Current State:** Amount outliers only use IQR and 3-sigma.  
**Gap:** Fabricated or tampered amounts deviate from Benford's first-digit distribution.  
**Business Impact:** Insider fraud or systematic amount manipulation is invisible to current rules.

### 5.4 GAP-04 — No Amount Pattern Analysis

**Current State:** No analysis of round-number bias, amount clustering, or progressive testing.  
**Gap:** Card-testing fraud (sequential small test amounts before a large charge) is not detected
at an aggregate pattern level.  
**Business Impact:** Missed identification of card-testing attacks across the merchant base.

### 5.5 GAP-05 — No Rule Co-occurrence Analysis

**Current State:** Each rule flag is stored independently (flag_high_value, flag_rapid, etc.)  
**Gap:** No analysis of which rules trigger together — these co-occurrence patterns are fraud
signatures.  
**Business Impact:** Analyst cannot prioritise which combinations are highest-risk.

### 5.6 GAP-06 — No RFM Customer Segmentation

**Current State:** Customers shown by fraud count only.  
**Gap:** No RFM (Recency, Frequency, Monetary) scoring to segment customer risk profiles.  
**Business Impact:** High-value low-frequency customers (most banks' best customers) cannot
be identified for premium protection.

### 5.7 GAP-07 — No Recovery Time Analytics

**Current State:** Recovery shown by status category only (Recovered / Partial / Unrecovered).  
**Gap:** No time-to-recovery analysis. No correlation between recovery time and recovery amount.  
**Business Impact:** Operations team cannot measure SLA efficiency or prioritise fast recovery.

### 5.8 GAP-08 — No Loss Concentration (Pareto) Analysis

**Current State:** Loss totalled and averaged.  
**Gap:** No Pareto analysis — do 20% of fraud cases cause 80% of the losses?  
**Business Impact:** Resource allocation is uninformed — equal effort on small and large losses.

### 5.9 GAP-09 — No Moving Average Trend Lines

**Current State:** Raw daily/monthly fraud charts with no smoothing.  
**Gap:** No 7-day, 30-day moving averages to separate signal from noise.  
**Business Impact:** Spikes from genuine fraud waves are indistinguishable from outlier days.

### 5.10 GAP-10 — No Channel-Shift Anomaly Analysis

**Current State:** Channel usage shown as aggregate distribution only.  
**Gap:** No detection of customers suddenly switching their usual transaction channel.  
**Business Impact:** Account takeover often manifests as channel shift (e.g., always uses UPI,
suddenly uses Net Banking to transfer a large amount).

### 5.11 GAP-11 — No Merchant Risk Profiling

**Current State:** Merchant name shown in transaction records only.  
**Gap:** No per-merchant fraud rate, fraud amount, or repeat-victim count.  
**Business Impact:** Merchants acting as fraud facilitators remain invisible in the analytics.

### 5.12 GAP-12 — No Composite Risk Score

**Current State:** Each transaction has a Risk_Priority (HIGH/MEDIUM/LOW) based on the
single highest rule triggered.  
**Gap:** No composite score that weights multiple co-occurring risk signals together.  
**Business Impact:** A transaction that scores MEDIUM on 6 rules is treated the same as one
that scores MEDIUM on 1 rule.

---

## 6. MODIFICATION PLAN — MODULE BY MODULE

---

### 6.1 `data_cleaning.py`

**Current Functions:** `run_cleaning_pipeline()`, `get_quality_score()`, `_time_period()`

#### MOD-01 — Add Benford's Law Distribution Check

**What to add:** A new function `benford_analysis(df)` that computes the observed
first-digit frequency distribution of `Transaction_Amount` and compares it to the
theoretical Benford distribution. Returns a deviation score and a per-digit breakdown.

**Statistical basis:**
```
Benford's Law: P(d) = log10(1 + 1/d)  for d in {1, 2, ..., 9}

Expected %:  d=1: 30.1%, d=2: 17.6%, d=3: 12.5%, d=4: 9.7%,
             d=5:  7.9%, d=6:  6.7%, d=7:  5.8%, d=8:  5.1%, d=9:  4.6%

Observed %:  first_digit(Transaction_Amount) for each row
MAD Score:   Mean Absolute Deviation = mean(|Observed% - Expected%|)
Conformance: MAD < 0.006 → Close conformance (genuine data)
             MAD 0.006–0.012 → Acceptable
             MAD 0.012–0.015 → Marginal
             MAD > 0.015 → Nonconformance (possible manipulation)
```

**New function signature:**
```python
def benford_analysis(df: pd.DataFrame) -> dict:
    # Returns: {digit: {expected_pct, observed_pct, deviation}, MAD_score, conformance_level}
```

**Files to modify:** `modules/data_cleaning.py`

---

#### MOD-02 — Add Distribution Shape Statistics

**What to add:** Extend `get_quality_score()` to also return distribution shape metrics —
skewness and kurtosis of `Transaction_Amount` — in the cleaning report.

**Statistical basis:**
```
Skewness = E[(X - μ)³] / σ³
  > 1.0 → Highly right-skewed (many small, few large amounts — normal for banking)
  Sudden change in skewness between time periods → possible manipulation

Kurtosis = E[(X - μ)⁴] / σ⁴ - 3
  High kurtosis → heavy tails → more extreme outliers than normal distribution
```

**New cleaning report keys:**
```python
report["amount_skewness"] = round(float(df["Transaction_Amount"].skew()), 4)
report["amount_kurtosis"] = round(float(df["Transaction_Amount"].kurtosis()), 4)
```

**Files to modify:** `modules/data_cleaning.py`

---

#### MOD-03 — Add Round-Number Bias Detection

**What to add:** A new function `round_number_analysis(df)` that identifies transactions
with suspiciously round amounts — a known indicator of fraudulent or fabricated transactions.

**Statistical basis:**
```
Round Amount Flags:
  - Divisible by 1000      → flag "round_1k"
  - Divisible by 500       → flag "round_500"
  - Divisible by 10000     → flag "round_10k"
  - Ending in .00          → flag "exact_rupee"

Round Amount Rate = count(round_amounts) / total_transactions
Expected baseline: Genuine txns have ~15% round numbers
Elevated rate (>35%) → suspicious amount fabrication
```

**Files to modify:** `modules/data_cleaning.py`

---

### 6.2 `fraud_detection.py`

**Current Functions:** 7 functions, 12 detection rules

#### MOD-04 — Add Rule Co-occurrence Analysis

**What to add:** A new function `rule_cooccurrence_matrix(df)` that builds a co-occurrence
matrix showing which pairs of fraud rules trigger together most frequently.

**Statistical basis:**
```
Co-occurrence Count:
  For each pair of rules (rule_i, rule_j):
    cooccurrence[i][j] = count of transactions where both flag_i = True AND flag_j = True

Co-occurrence Rate:
    rate[i][j] = cooccurrence[i][j] / count(flag_i = True)
    (What % of rule_i triggers also have rule_j active)

High co-occurrence (>60%) → Fraud signature pattern
```

**New function signature:**
```python
def rule_cooccurrence_matrix(df: pd.DataFrame) -> pd.DataFrame:
    # Returns NxN DataFrame where N = number of rules
    # Cells = co-occurrence count
```

**Files to modify:** `modules/fraud_detection.py`

---

#### MOD-05 — Add Composite Risk Score

**What to add:** A new function `compute_risk_score(row)` that assigns a numeric composite
score (0–100) to each flagged transaction by weighting the number and severity of triggered rules.

**Scoring formula:**
```
Rule Weights:
  HIGH priority rule   = 15 points each
  MEDIUM priority rule = 8 points each

Base Score = sum(weights of all triggered rules)
Capped Score = min(Base Score, 100)

Risk Bands:
  0–24    → LOW
  25–49   → MEDIUM
  50–74   → HIGH
  75–100  → CRITICAL
```

**New DataFrame column added:**
```
"Composite_Risk_Score"  → 0–100 integer
"Risk_Band"             → LOW / MEDIUM / HIGH / CRITICAL
```

**Files to modify:** `modules/fraud_detection.py`

---

#### MOD-06 — Add Channel-Shift Anomaly Rule (Rule 13)

**What to add:** A 13th detection rule `_flag_channel_shift(df)` that flags customers who
make a transaction on a channel they have never or rarely used before.

**Statistical basis:**
```
Per customer, compute:
  dominant_channel = mode(Transaction_Type) for all prior transactions
  channel_usage_rate[channel] = count(channel) / total_transactions

Flag if:
  current transaction's channel has usage_rate < 5%
  AND current transaction amount > customer's mean amount

This catches account takeover patterns where the attacker uses
an unfamiliar channel to avoid detection by the genuine customer.
```

**Files to modify:** `modules/fraud_detection.py`

---

### 6.3 `transaction_analytics.py`

**Current Functions:** 9 functions

#### MOD-07 — Add Quarter-over-Quarter (QoQ) Growth Analysis

**What to add:** A new function `quarterly_trend(df)` and a `qoq_growth(df)` function that
computes quarter-over-quarter percentage change in fraud cases and fraud amounts.

**Statistical basis:**
```
QoQ Growth Rate = ((Current_Quarter_Value - Prior_Quarter_Value)
                    / Prior_Quarter_Value) × 100

Quarters:
  Q1: Jan–Mar
  Q2: Apr–Jun
  Q3: Jul–Sep
  Q4: Oct–Dec

Applied to:
  - Total transactions per quarter
  - Fraud cases per quarter
  - Fraud amount per quarter
  - Recovery amount per quarter
```

**New function signatures:**
```python
def quarterly_trend(df: pd.DataFrame) -> pd.DataFrame:
    # Returns DataFrame with columns: Quarter, Total_Txns, Fraud_Cases, Fraud_Amount, QoQ_Growth_%

def yoy_comparison(df: pd.DataFrame) -> pd.DataFrame:
    # Returns side-by-side year comparison for each metric
```

**Files to modify:** `modules/transaction_analytics.py`

---

#### MOD-08 — Add Moving Average Trend Lines

**What to add:** Extend `daily_trend()` to also return 7-day and 30-day moving averages
of fraud amounts alongside the raw daily values.

**Statistical basis:**
```
7-day Moving Average  (MA7):
  MA7[t] = mean(Fraud_Amount[t-6], ..., Fraud_Amount[t])

30-day Moving Average (MA30):
  MA30[t] = mean(Fraud_Amount[t-29], ..., Fraud_Amount[t])

Using pandas:
  df["MA7"]  = df["Fraud_Amount"].rolling(window=7,  min_periods=1).mean()
  df["MA30"] = df["Fraud_Amount"].rolling(window=30, min_periods=1).mean()

Purpose: Smooth out daily noise, reveal underlying trend direction
```

**Files to modify:** `modules/transaction_analytics.py`

---

#### MOD-09 — Add Intra-Day Fraud Burst Detection

**What to add:** A new function `intradday_burst_analysis(df)` that identifies specific
15-minute or 30-minute windows within a day where fraud transaction rate is statistically
elevated above the daily baseline.

**Statistical basis:**
```
Per 30-minute slot per day:
  slot_rate = fraud_txns_in_slot / total_txns_in_slot

Baseline rate = overall fraud rate for the full dataset
Z-score = (slot_rate - baseline_rate) / std(all_slot_rates)

Z > 2 → Elevated fraud burst in this time slot
```

**Files to modify:** `modules/transaction_analytics.py`

---

#### MOD-10 — Add Coefficient of Variation per Channel

**What to add:** Extend `channel_summary()` to include the Coefficient of Variation (CV)
of transaction amounts per channel — a measure of relative amount volatility.

**Statistical basis:**
```
CV = (Standard Deviation / Mean) × 100

High CV → Highly variable amounts on this channel (more noise, harder to flag)
Low CV  → Consistent amounts on this channel (easier to detect outliers)

Channels with high CV need wider fraud detection thresholds.
Channels with low CV can use tighter thresholds.
```

**Files to modify:** `modules/transaction_analytics.py`

---

### 6.4 `fraud_loss_analysis.py`

**Current Functions:** 6 functions

#### MOD-11 — Add Pareto (80/20) Loss Concentration Analysis

**What to add:** A new function `pareto_analysis(df)` that computes what percentage of
confirmed fraud cases account for 80% of the total financial loss.

**Statistical basis:**
```
1. Sort confirmed fraud transactions by Transaction_Amount (descending)
2. Compute cumulative sum of amounts
3. Find the row index where cumulative_sum >= 80% of total fraud loss
4. Pareto Index = (number of transactions to reach 80%) / total_transactions × 100

Low Pareto Index → Losses concentrated in few high-value cases
                   → Prioritise high-value case investigation

High Pareto Index → Losses spread across many small cases
                   → Need volume-based mitigation strategies
```

**New function signature:**
```python
def pareto_analysis(df: pd.DataFrame) -> dict:
    # Returns: {
    #   "top_20pct_cases"  : int,   # transaction count in top 20%
    #   "top_20pct_loss"   : float, # loss from top 20% cases
    #   "top_20pct_loss_pct": float, # % of total loss from top 20% cases
    #   "cases_for_80pct_loss": int, # how many cases cause 80% loss
    #   "pareto_df"        : pd.DataFrame  # cumulative sorted fraud table
    # }
```

**Files to modify:** `modules/fraud_loss_analysis.py`

---

#### MOD-12 — Add Month-over-Month (MoM) Growth Analysis

**What to add:** Extend `monthly_loss()` to include MoM percentage change columns for
fraud cases, fraud amount, and recovered amount.

**Statistical basis:**
```
MoM Fraud Growth = ((Current_Month - Previous_Month) / Previous_Month) × 100

Applied to:
  Fraud_Cases_MoM_%  = percentage change in fraud case count
  Fraud_Amount_MoM_% = percentage change in fraud amount
  Recovered_MoM_%    = percentage change in recovery amount

Using pandas:
  df["Fraud_Cases_MoM_%"]  = df["Fraud_Cases"].pct_change() * 100
  df["Fraud_Amount_MoM_%"] = df["Fraud_Amount"].pct_change() * 100
```

**Files to modify:** `modules/fraud_loss_analysis.py`

---

#### MOD-13 — Add Loss-to-Volume Ratio Trending

**What to add:** A new function `loss_volume_ratio(df)` that tracks the ratio of fraud
amount to total transaction volume over time.

**Statistical basis:**
```
Monthly Loss-to-Volume Ratio:
  Ratio[month] = Fraud_Amount[month] / Total_Transaction_Volume[month] × 100

Increasing ratio → Fraud is growing faster than legitimate business
Decreasing ratio → Fraud controls improving
Stable ratio     → Fraud tracks business volume (baseline)
```

**Files to modify:** `modules/fraud_loss_analysis.py`

---

### 6.5 `geographical_analysis.py`

**Current Functions:** 7 functions

#### MOD-14 — Add Urban vs. Tier-2 Fraud Rate Comparison

**What to add:** A new function `urban_tier_analysis(df)` that classifies cities into
metro, tier-2, and tier-3 categories and compares fraud metrics across tiers.

**City Classification (rule-based):**
```
Metro (Tier-1):   Mumbai, Delhi, Bangalore, Chennai, Hyderabad, Kolkata
Tier-2:           Pune, Ahmedabad, Jaipur, Lucknow, Chandigarh, Surat
Tier-3:           All remaining cities

Metrics per tier:
  - Fraud Rate %    = fraud_cases / total_cases × 100
  - Avg Fraud Amount
  - Recovery Rate %
  - Most Common Fraud Type (mode of Fraud_Reason)
```

**Files to modify:** `modules/geographical_analysis.py`

---

#### MOD-15 — Add State-Level Fraud Growth Rate

**What to add:** Extend `state_summary()` to include a time-based dimension — fraud case
growth rate between the first and second half of the dataset date range.

**Statistical basis:**
```
Split dataset at median date:
  First_Half  = transactions before median_date
  Second_Half = transactions from median_date onward

Per state:
  Growth_Rate = ((Fraud_Cases_H2 - Fraud_Cases_H1) / Fraud_Cases_H1) × 100

Positive  → Fraud increasing in this state
Negative  → Fraud decreasing (possibly due to controls)
```

**Files to modify:** `modules/geographical_analysis.py`

---

#### MOD-16 — Add Geographic Concentration Index (Gini-style)

**What to add:** A new function `geographic_concentration(df)` that measures how
geographically concentrated fraud losses are using a Gini-inspired concentration coefficient.

**Statistical basis:**
```
Lorenz Curve for Fraud Loss (by state):
  1. Sort states by Fraud_Amount ascending
  2. Compute cumulative % of states vs. cumulative % of fraud amount
  3. Gini Coefficient = 1 - 2 × (area under Lorenz Curve)

Result interpretation:
  Gini = 0   → Fraud perfectly distributed across all states
  Gini = 1   → All fraud concentrated in one state

High Gini → Targeted state-level controls are most effective
Low Gini  → Nationwide controls required
```

**Files to modify:** `modules/geographical_analysis.py`

---

### 6.6 `customer_analysis.py`

**Current Functions:** 5 functions

#### MOD-17 — Add RFM Customer Risk Segmentation

**What to add:** A new function `rfm_segmentation(df)` that scores each customer using
Recency, Frequency, and Monetary dimensions and classifies them into risk segments.

**Statistical basis:**
```
Reference Date = max(Transaction_Date) + 1 day

Recency  (R) = days since customer's last transaction
             Low R (recent activity) → higher risk if other flags present

Frequency (F) = total number of transactions by customer
             High F → more exposure to fraud

Monetary (M)  = total transaction amount by customer
             High M → higher financial exposure

Scoring (quintile-based, 1–5):
  R_Score = 5 for lowest R (most recent), 1 for highest R
  F_Score = 5 for highest F, 1 for lowest F
  M_Score = 5 for highest M, 1 for lowest M

RFM_Score = R_Score + F_Score + M_Score  (3–15)

Risk Segments:
  RFM 13–15 → "Premium High-Exposure" (high value, frequent, recent)
  RFM 10–12 → "Active Mid-Risk"
  RFM 7–9   → "Moderate Activity"
  RFM 4–6   → "Low Activity"
  RFM 3     → "Dormant / Inactive"

Using pandas:
  df["R_Score"] = pd.qcut(df["Recency"],  q=5, labels=[5,4,3,2,1]).astype(int)
  df["F_Score"] = pd.qcut(df["Frequency"],q=5, labels=[1,2,3,4,5]).astype(int)
  df["M_Score"] = pd.qcut(df["Monetary"], q=5, labels=[1,2,3,4,5]).astype(int)
```

**New function signature:**
```python
def rfm_segmentation(df: pd.DataFrame) -> pd.DataFrame:
    # Returns DataFrame with RFM scores and segment labels per customer
```

**Files to modify:** `modules/customer_analysis.py`

---

#### MOD-18 — Add Customer Behavioral Deviation Scoring

**What to add:** A new function `behavioral_deviation_score(df)` that computes a
per-transaction deviation from the customer's rolling 30-day baseline.

**Statistical basis:**
```
Per customer, per transaction:
  Rolling_Mean_30d = mean of Transaction_Amount for the 30 days prior to this transaction
  Rolling_Std_30d  = std  of Transaction_Amount for the 30 days prior

Deviation_Score = (Transaction_Amount - Rolling_Mean_30d) / Rolling_Std_30d

Interpretation:
  Score > 3.0  → Extreme deviation (high anomaly)
  Score > 2.0  → Significant deviation (medium anomaly)
  Score > 1.5  → Mild deviation (flag for review)
  Score ≤ 1.5  → Within normal range

Using pandas:
  df_sorted = df.sort_values(["Customer_ID", "Transaction_Date"])
  df["Rolling_Mean_30d"] = df_sorted.groupby("Customer_ID")["Transaction_Amount"]
                              .transform(lambda x: x.rolling("30D", on=date_col).mean().shift(1))
  df["Deviation_Score"]  = (df["Transaction_Amount"] - df["Rolling_Mean_30d"]) / rolling_std
```

**Files to modify:** `modules/customer_analysis.py`

---

#### MOD-19 — Add Merchant Interaction Risk Profiling

**What to add:** A new function `merchant_risk_profile(df)` that scores each merchant
by their association with fraud transactions.

**Statistical basis:**
```
Per merchant:
  Total_Txns     = count of all transactions at this merchant
  Fraud_Txns     = count of confirmed fraud transactions at this merchant
  Fraud_Rate_%   = Fraud_Txns / Total_Txns × 100
  Avg_Fraud_Amt  = mean fraud amount at this merchant
  Unique_Victims = count of unique customers with fraud at this merchant
  Repeat_Victim_Rate = customers with ≥2 fraud txns at this merchant / Unique_Victims

Risk Score:
  High   → Fraud_Rate_% > 15% OR Unique_Victims > 5
  Medium → Fraud_Rate_% 5–15%
  Low    → Fraud_Rate_% < 5%
```

**Files to modify:** `modules/customer_analysis.py`

---

### 6.7 `visualizations.py`

**Current Functions:** 14 functions (11 chart types)

#### MOD-20 — Add Moving Average Overlay Chart

**What to add:** A new function `moving_average_chart(daily_df)` that plots raw daily
fraud amounts alongside 7-day and 30-day moving average lines on a dual-trace line chart.

**Chart type:** Plotly `go.Scatter` (3 traces: raw, MA7, MA30)  
**Colors:** Raw = light grey, MA7 = amber, MA30 = red  
**Files to modify:** `modules/visualizations.py`

---

#### MOD-21 — Add Benford's Law Bar Chart

**What to add:** A new function `benford_chart(benford_df)` that shows a grouped bar
chart comparing the observed first-digit distribution against the theoretical Benford
distribution, with an MAD annotation.

**Chart type:** Plotly `go.Bar` (grouped — 2 series: Observed, Expected)  
**Colors:** Observed = blue, Expected = grey  
**Files to modify:** `modules/visualizations.py`

---

#### MOD-22 — Add Pareto Cumulative Loss Chart

**What to add:** A new function `pareto_chart(pareto_df)` that plots fraud transactions
sorted by amount (descending) with a cumulative loss percentage line overlaid — a classic
Pareto/80-20 chart.

**Chart type:** Plotly `make_subplots` — bar (individual amounts) + line (cumulative %)  
**Files to modify:** `modules/visualizations.py`

---

#### MOD-23 — Add Rule Co-occurrence Heatmap

**What to add:** A new function `cooccurrence_heatmap(cooccurrence_df)` that renders
the rule co-occurrence matrix as a colour-coded heatmap with rule names on both axes.

**Chart type:** Plotly `go.Heatmap`  
**Color scale:** Reds (more co-occurrence = deeper red)  
**Files to modify:** `modules/visualizations.py`

---

#### MOD-24 — Add RFM Scatter Plot

**What to add:** A new function `rfm_scatter(rfm_df)` that plots each customer as a
bubble scatter chart with Frequency on X-axis, Monetary on Y-axis, and bubble size
representing Recency, coloured by RFM Segment.

**Chart type:** Plotly `go.Scatter` with `mode="markers"` and size encoding  
**Files to modify:** `modules/visualizations.py`

---

#### MOD-25 — Add QoQ Grouped Bar Chart

**What to add:** A new function `quarterly_comparison_chart(qoq_df)` that shows
quarterly fraud amounts grouped by year for side-by-side year-over-year comparison.

**Chart type:** Plotly `go.Bar` with `barmode="group"`  
**Files to modify:** `modules/visualizations.py`

---

### 6.8 `report_generation.py`

**Current Functions:** 14 functions

#### MOD-26 — Add Statistical Summary Report

**What to add:** A new function `statistical_report(stats_dict, benford_dict, pareto_dict)`
that generates a dedicated Statistical Analysis Excel report with:
- Sheet 1: Descriptive statistics (mean, median, std, IQR, skewness, kurtosis)
- Sheet 2: Benford's Law analysis (digit, expected %, observed %, deviation)
- Sheet 3: Pareto analysis (cumulative loss table)
- Sheet 4: QoQ growth table
- Sheet 5: MoM growth table

**Files to modify:** `modules/report_generation.py`

---

#### MOD-27 — Add Customer Risk Intelligence Report

**What to add:** A new function `customer_risk_report(rfm_df, merchant_df, deviation_df)`
that consolidates RFM scores, merchant risk profiles, and behavioral deviation scores.

**Files to modify:** `modules/report_generation.py`

---

### 6.9 New Module: `statistical_analysis.py`

**Purpose:** A dedicated module for advanced statistical analysis functions that do not
belong to any existing module.

**Location:** `bank_fraud_analytics/modules/statistical_analysis.py`

#### Function: `benford_analysis(df)`

```python
def benford_analysis(df: pd.DataFrame) -> dict:
    """
    Applies Benford's Law to Transaction_Amount.
    Returns per-digit expected/observed % and an MAD conformance score.
    """
    expected = {d: np.log10(1 + 1/d) * 100 for d in range(1, 10)}
    amounts  = df["Transaction_Amount"].dropna()
    # Extract first significant digit
    first_digits = amounts.apply(lambda x: int(str(abs(x)).lstrip("0.").lstrip("0")[0])
                                 if str(abs(x)).replace(".", "").lstrip("0") else None).dropna()
    observed = first_digits.value_counts(normalize=True).sort_index() * 100
    # Build result
    rows = []
    for d in range(1, 10):
        exp = expected[d]
        obs = float(observed.get(d, 0))
        rows.append({"Digit": d, "Expected_%": round(exp, 2),
                     "Observed_%": round(obs, 2), "Deviation": round(abs(obs - exp), 2)})
    result_df = pd.DataFrame(rows)
    mad = result_df["Deviation"].mean()
    conformance = ("Close" if mad < 0.6 else "Acceptable" if mad < 1.2
                   else "Marginal" if mad < 1.5 else "Nonconformance")
    return {"table": result_df, "MAD": round(mad, 4), "Conformance": conformance}
```

#### Function: `descriptive_stats_full(df)`

```python
def descriptive_stats_full(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns extended descriptive statistics for Transaction_Amount including:
    mean, median, mode, std, variance, skewness, kurtosis,
    min, max, range, q1, q3, IQR, CV (coefficient of variation),
    percentiles (5th, 10th, 25th, 50th, 75th, 90th, 95th, 99th).
    """
```

#### Function: `z_score_analysis(df)`

```python
def z_score_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes global Z-score for each transaction's amount relative to the
    full dataset distribution (not per-customer).
    Adds: Global_Z_Score, Global_Z_Band (Normal/Moderate/High/Extreme)
    """
    mean = df["Transaction_Amount"].mean()
    std  = df["Transaction_Amount"].std()
    df["Global_Z_Score"] = ((df["Transaction_Amount"] - mean) / std).round(4)
    df["Global_Z_Band"]  = pd.cut(
        df["Global_Z_Score"].abs(),
        bins=[0, 1, 2, 3, np.inf],
        labels=["Normal", "Moderate", "High", "Extreme"]
    )
    return df
```

#### Function: `correlation_analysis(df)`

```python
def correlation_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes Pearson correlation between all numeric columns:
    Transaction_Amount, Account_Balance, Recovered_Amount, Hour.
    Returns correlation matrix DataFrame.
    """
    numeric_cols = ["Transaction_Amount", "Account_Balance", "Recovered_Amount", "Hour"]
    available    = [c for c in numeric_cols if c in df.columns]
    return df[available].corr(method="pearson").round(4)
```

#### Function: `seasonality_index(df)`

```python
def seasonality_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes a fraud seasonality index per month-of-year (1–12).
    Index > 1.0 → That month has above-average fraud rate
    Index < 1.0 → Below-average fraud rate

    Formula:
      Monthly_Average_Fraud_Rate = fraud_cases[month] / total_months_sampled
      Overall_Monthly_Average    = total_fraud_cases / 12
      Seasonality_Index[month]   = Monthly_Average / Overall_Monthly_Average
    """
```

#### Function: `percentile_bands(df)`

```python
def percentile_bands(df: pd.DataFrame) -> pd.DataFrame:
    """
    Classifies each transaction into percentile bands based on amount:
    Bottom 25% / 25–50% / 50–75% / 75–90% / 90–95% / 95–99% / Top 1%
    Adds: "Amount_Percentile_Band" column to df.
    """
    percentiles = df["Transaction_Amount"].quantile([0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    df["Amount_Percentile_Band"] = pd.cut(
        df["Transaction_Amount"],
        bins=[-np.inf, percentiles[0.25], percentiles[0.50], percentiles[0.75],
              percentiles[0.90], percentiles[0.95], percentiles[0.99], np.inf],
        labels=["Bottom 25%", "25–50%", "50–75%", "75–90%", "90–95%", "95–99%", "Top 1%"]
    )
    return df
```

---

### 6.10 New Module: `pattern_intelligence.py`

**Purpose:** A dedicated module for fraud pattern intelligence — rule co-occurrence,
amount clustering, card-testing patterns, and merchant fraud network detection.

**Location:** `bank_fraud_analytics/modules/pattern_intelligence.py`

#### Function: `rule_cooccurrence_matrix(df)`

```python
def rule_cooccurrence_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns an NxN co-occurrence matrix for all flag_* columns.
    Cell [i][j] = number of transactions where both rule_i and rule_j are True.
    """
```

#### Function: `amount_clustering(df)`

```python
def amount_clustering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Groups Transaction_Amount into clusters using fixed-width bins and
    identifies which clusters have disproportionately high fraud rates.

    Bins: 0–500, 500–1K, 1K–5K, 5K–10K, 10K–50K, 50K–100K, 100K–500K, 500K+

    Returns DataFrame: Bin, Total_Txns, Fraud_Txns, Fraud_Rate_%, Avg_Amount
    High fraud rate bin → potentially targeted amount range
    """
```

#### Function: `progressive_amount_detection(df)`

```python
def progressive_amount_detection(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detects card-testing fraud pattern:
    Same customer, monotonically increasing transaction amounts within 24 hours.

    Algorithm:
      Per customer per day:
        Sort transactions by time
        Check if amounts are strictly increasing: amt[0] < amt[1] < ... < amt[n]
        Minimum 3 transactions required
        Flag customer-day combos where this pattern holds

    Returns: flagged customer-day pairs with transaction details
    """
```

#### Function: `merchant_fraud_network(df)`

```python
def merchant_fraud_network(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identifies merchants associated with multiple fraud victims — potential
    fraudulent merchant nodes in a fraud network.

    Metrics per merchant:
      Unique_Fraud_Customers = count(distinct Customer_ID where Fraud)
      Total_Fraud_Amount     = sum(Transaction_Amount where Fraud)
      Fraud_Rate_%           = fraud_txns / total_txns × 100
      Repeat_Victim_Rate_%   = customers with ≥2 fraud txns here / unique_fraud_customers

    High-risk merchant threshold: Unique_Fraud_Customers ≥ 3 OR Fraud_Rate_% > 20
    """
```

#### Function: `fraud_signature_patterns(df)`

```python
def fraud_signature_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identifies common multi-rule fraud signatures from co-occurrence analysis.
    A signature is a set of 2+ rules that co-occur in ≥10 transactions.

    Returns: DataFrame of signatures with frequency and total financial exposure.
    """
```

#### Function: `velocity_metrics(df)`

```python
def velocity_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes per-customer transaction velocity metrics:
      - Txns per day (average and peak)
      - Amount per day (average and peak)
      - Inter-transaction gap: average minutes between consecutive transactions
      - Minimum inter-transaction gap (fastest consecutive pair)

    Useful for detecting bots or automated fraud scripts.
    Returns per-customer velocity summary DataFrame.
    """
```

---

### 6.11 `app.py` — Dashboard Enhancements

#### MOD-28 — New Page: Statistical Analysis Center

Add a new navigation page **"📐 Statistical Analysis"** between
"📈 Fraud Pattern Analysis" and "🛡️ Fraud Solutions & Prevention".

**Tab structure:**
```
Tab 1: 📊 Descriptive Statistics
  - Full descriptive stats table (mean, median, mode, std, IQR, skewness, kurtosis, CV)
  - Percentile bands distribution chart
  - Z-score band distribution chart

Tab 2: 📈 Benford's Law Analysis
  - Benford grouped bar chart (Observed vs. Expected)
  - MAD score with conformance verdict
  - Per-digit deviation table

Tab 3: 🔗 Correlation Analysis
  - Pearson correlation heatmap (Amount × Balance × Recovered × Hour)
  - Interpretation guide

Tab 4: 📅 Seasonality Analysis
  - Seasonality index bar chart (by month)
  - Interpretation: months above 1.0 are high-fraud months

Tab 5: 🎯 Amount Patterns
  - Amount clustering chart (fraud rate by amount bin)
  - Round-number bias analysis
  - Progressive amount detection results
```

---

#### MOD-29 — New Page: Advanced Pattern Intelligence

Add a new navigation page **"🧩 Pattern Intelligence"**.

**Tab structure:**
```
Tab 1: 🔗 Rule Co-occurrence
  - Co-occurrence heatmap (NxN rules matrix)
  - Top 10 co-occurring rule pairs table
  - Fraud signature patterns table

Tab 2: 🛒 Merchant Intelligence
  - Merchant risk profiling table (sortable by fraud rate)
  - Top 10 high-risk merchants bar chart
  - Merchant fraud network table

Tab 3: 🃏 Card-Testing Detection
  - Progressive amount pattern detection results
  - Flagged customer-day pairs table

Tab 4: ⚡ Velocity Analytics
  - Customer transaction velocity table
  - Anomalous velocity customers (>2 std above mean velocity)
```

---

#### MOD-30 — Enhance Existing Customer Analytics Page

Extend the existing **"👤 Customer Analytics"** page with two new tabs:

```
Tab 4: 📊 RFM Segmentation
  - RFM scores table with segment labels
  - RFM scatter plot (Frequency × Monetary, bubble = Recency)
  - Segment distribution donut chart

Tab 5: 📉 Behavioral Deviation
  - Per-transaction deviation scores table
  - Customers with Deviation_Score > 3.0 (extreme anomalies)
  - Deviation score distribution histogram
```

---

#### MOD-31 — Enhance Existing Fraud Loss Analysis Page

Extend the existing **"💸 Fraud Loss Analysis"** page with two new tabs:

```
Tab 5: 📉 Pareto Analysis
  - Pareto chart (individual fraud amounts + cumulative % line)
  - 80/20 concentration summary KPIs

Tab 6: 📈 MoM / QoQ Growth
  - Month-over-Month growth table with traffic-light colour coding
  - Quarter-over-Quarter comparison grouped bar chart
  - Loss-to-volume ratio trend line
```

---

#### MOD-32 — Enhance Existing Transaction Analytics Page

Extend the existing **"📊 Transaction Analytics"** page:

```
Tab 1 (Time Trends) — Add:
  - 7-day and 30-day moving average overlay on daily fraud chart
  - Seasonality index chart

Tab 3 (Time Patterns) — Add:
  - 30-minute burst analysis chart for the selected date range
  - Channel-shift anomaly summary table

Tab 2 (Channel Analysis) — Add:
  - Coefficient of Variation per channel (bar chart)
  - Channel-shift flagged customers count
```

---

## 7. ANALYTICS FORMULAS REFERENCE

| Formula | Used In | Module |
|---|---|---|
| `IQR = Q3 - Q1` | Outlier detection | `data_cleaning.py` |
| `Lower = Q1 - 3×IQR` | Outlier bound | `data_cleaning.py` |
| `Z = (x - μ) / σ` | Per-customer spike, global Z-score | `fraud_detection.py`, `statistical_analysis.py` |
| `Benford P(d) = log₁₀(1 + 1/d)` | First-digit distribution | `statistical_analysis.py` |
| `MAD = mean(\|Observed - Expected\|)` | Benford conformance | `statistical_analysis.py` |
| `CV = (σ / μ) × 100` | Channel amount volatility | `transaction_analytics.py` |
| `Skewness = E[(x-μ)³] / σ³` | Distribution shape | `statistical_analysis.py` |
| `Kurtosis = E[(x-μ)⁴] / σ⁴ - 3` | Tail heaviness | `statistical_analysis.py` |
| `RFM_Score = R + F + M (quintile)` | Customer segmentation | `customer_analysis.py` |
| `Dev_Score = (x - 30d_mean) / 30d_std` | Behavioral baseline | `customer_analysis.py` |
| `MoM % = (Curr - Prev) / Prev × 100` | Monthly growth rate | `fraud_loss_analysis.py` |
| `QoQ % = (CurrQ - PrevQ) / PrevQ × 100` | Quarterly growth | `transaction_analytics.py` |
| `Pareto CumSum% = cumsum(Amount) / total` | Loss concentration | `fraud_loss_analysis.py` |
| `Seasonality Index = Monthly_Avg / Overall_Avg` | Fraud seasonality | `statistical_analysis.py` |
| `Gini = 1 - 2 × area(Lorenz curve)` | Geographic concentration | `geographical_analysis.py` |
| `Composite Score = Σ(rule_weight)` | Risk prioritisation | `fraud_detection.py` |
| `MA_7 = rolling(7).mean()` | Trend smoothing | `transaction_analytics.py` |
| `Loss-Volume Ratio = Fraud_Amt / Total_Vol × 100` | Loss trending | `fraud_loss_analysis.py` |
| `Velocity = Txns / Time_Period` | Bot detection | `pattern_intelligence.py` |
| `Pearson r = Σ(x-μₓ)(y-μᵧ) / (n·σₓ·σᵧ)` | Variable correlation | `statistical_analysis.py` |

---

## 8. NEW DASHBOARD PAGES

| Page Name | Navigation Label | Position in Sidebar |
|---|---|---|
| Statistical Analysis Center | 📐 Statistical Analysis | After Fraud Pattern Analysis |
| Advanced Pattern Intelligence | 🧩 Pattern Intelligence | After Statistical Analysis |

**Updated navigation order:**
```
🏠 Executive Dashboard
📊 Transaction Analytics
🔍 Fraud Detection Center
💸 Fraud Loss Analysis
🗺️ Geographical Intelligence
👤 Customer Analytics
📈 Fraud Pattern Analysis
📐 Statistical Analysis          ← NEW
🧩 Pattern Intelligence          ← NEW
🛡️ Fraud Solutions & Prevention
📋 Fraud Case Management
🗂️ Data Management
📥 Reports & Downloads
```

---

## 9. IMPLEMENTATION PRIORITY MATRIX

### Priority 1 — High Impact, Low Effort (Implement First)

| Ref | Enhancement | File | Effort | Impact |
|---|---|---|---|---|
| MOD-02 | Skewness & Kurtosis in cleaning report | `data_cleaning.py` | Low | Medium |
| MOD-07 | QoQ Growth analysis | `transaction_analytics.py` | Low | High |
| MOD-08 | Moving average trend lines (MA7, MA30) | `transaction_analytics.py` | Low | High |
| MOD-11 | Pareto loss concentration | `fraud_loss_analysis.py` | Low | High |
| MOD-12 | Month-over-Month growth columns | `fraud_loss_analysis.py` | Low | Medium |
| MOD-20 | Moving average overlay chart | `visualizations.py` | Low | High |
| MOD-22 | Pareto cumulative loss chart | `visualizations.py` | Low | High |

### Priority 2 — High Impact, Medium Effort (Implement Second)

| Ref | Enhancement | File | Effort | Impact |
|---|---|---|---|---|
| MOD-01 | Benford's Law analysis | New `statistical_analysis.py` | Medium | High |
| MOD-05 | Composite risk score | `fraud_detection.py` | Medium | High |
| MOD-04 | Rule co-occurrence matrix | `fraud_detection.py` | Medium | High |
| MOD-17 | RFM customer segmentation | `customer_analysis.py` | Medium | High |
| MOD-18 | Behavioral deviation scoring | `customer_analysis.py` | Medium | High |
| MOD-19 | Merchant risk profiling | `customer_analysis.py` | Medium | High |
| MOD-28 | Statistical Analysis Center page | `app.py` | Medium | High |
| MOD-29 | Pattern Intelligence page | `app.py` | Medium | High |

### Priority 3 — Medium Impact, Medium Effort (Implement Third)

| Ref | Enhancement | File | Effort | Impact |
|---|---|---|---|---|
| MOD-03 | Round-number bias detection | `data_cleaning.py` | Medium | Medium |
| MOD-06 | Channel-shift anomaly rule (Rule 13) | `fraud_detection.py` | Medium | Medium |
| MOD-09 | Intra-day burst detection | `transaction_analytics.py` | Medium | Medium |
| MOD-10 | Coefficient of variation per channel | `transaction_analytics.py` | Low | Medium |
| MOD-13 | Loss-to-volume ratio trending | `fraud_loss_analysis.py` | Low | Medium |
| MOD-14 | Urban vs. tier-2 city analysis | `geographical_analysis.py` | Medium | Medium |
| MOD-16 | Geographic Gini concentration index | `geographical_analysis.py` | Medium | Medium |
| MOD-23 | Rule co-occurrence heatmap | `visualizations.py` | Medium | High |
| MOD-24 | RFM scatter plot | `visualizations.py` | Low | High |

### Priority 4 — Specialised Analytics (Implement Last)

| Ref | Enhancement | File | Effort | Impact |
|---|---|---|---|---|
| MOD-15 | State fraud growth rate | `geographical_analysis.py` | Medium | Medium |
| MOD-25 | QoQ grouped bar chart | `visualizations.py` | Low | Medium |
| MOD-26 | Statistical summary Excel report | `report_generation.py` | Medium | Medium |
| MOD-27 | Customer risk intelligence report | `report_generation.py` | Medium | Medium |
| MOD-30 | RFM + deviation tabs in Customer page | `app.py` | Medium | High |
| MOD-31 | Pareto + MoM/QoQ tabs in Loss page | `app.py` | Medium | High |
| MOD-32 | MA + burst + channel tabs in Txn page | `app.py` | Medium | Medium |

---

## 10. FILE MODIFICATION SUMMARY

| File | Action | Modifications |
|---|---|---|
| `modules/data_cleaning.py` | Modify | MOD-01 (Benford), MOD-02 (skewness/kurtosis), MOD-03 (round-number) |
| `modules/fraud_detection.py` | Modify | MOD-04 (co-occurrence), MOD-05 (composite score), MOD-06 (channel shift) |
| `modules/transaction_analytics.py` | Modify | MOD-07 (QoQ), MOD-08 (MA7/MA30), MOD-09 (intra-day burst), MOD-10 (CV) |
| `modules/fraud_loss_analysis.py` | Modify | MOD-11 (Pareto), MOD-12 (MoM growth), MOD-13 (loss-volume ratio) |
| `modules/geographical_analysis.py` | Modify | MOD-14 (urban/tier), MOD-15 (state growth), MOD-16 (Gini) |
| `modules/customer_analysis.py` | Modify | MOD-17 (RFM), MOD-18 (deviation scoring), MOD-19 (merchant risk) |
| `modules/visualizations.py` | Modify | MOD-20 to MOD-25 (6 new chart functions) |
| `modules/report_generation.py` | Modify | MOD-26 (stats report), MOD-27 (customer risk report) |
| `modules/statistical_analysis.py` | **New File** | Benford, full descriptive stats, Z-score, correlation, seasonality, percentile bands |
| `modules/pattern_intelligence.py` | **New File** | Co-occurrence, amount clustering, progressive detection, merchant network, velocity |
| `app.py` | Modify | MOD-28 (Statistical Analysis page), MOD-29 (Pattern Intelligence page), MOD-30 to MOD-32 (enhanced existing pages) |
| `requirements.txt` | No change needed | All required libraries already listed |

### Total Count of Modifications

| Category | Count |
|---|---|
| Existing module modifications | 24 (across 8 existing modules) |
| New analytics functions | 11 (across 2 new modules) |
| New dashboard pages | 2 |
| Enhanced dashboard pages | 3 |
| New chart types | 6 |
| New report types | 2 |
| **Total discrete changes** | **48** |

---

## APPENDIX A — Statistics Reference Quick Guide

| Term | Formula | Interpretation for Fraud Analytics |
|---|---|---|
| Mean | Σx / n | Average transaction amount |
| Median | Middle value | Robust central amount (less affected by large frauds) |
| Mode | Most frequent value | Common transaction amount |
| Std Dev | √(Σ(x-μ)²/n) | Spread of amounts — high std = high variability |
| IQR | Q3 - Q1 | Middle 50% spread — used for outlier detection |
| Skewness | E[(x-μ)³]/σ³ | > 0 = right-skewed (many small, few large) |
| Kurtosis | E[(x-μ)⁴]/σ⁴ - 3 | > 3 = heavy tails (more extreme amounts) |
| Z-score | (x - μ) / σ | Standard deviations from mean — > 3 is extreme |
| CV | σ/μ × 100 | Relative variability — compare across channels |
| IQR Outlier | x < Q1-3×IQR or x > Q3+3×IQR | Statistical outlier flag |
| Pearson r | Cov(X,Y)/(σX·σY) | Linear correlation between variables |
| Gini | 1 - 2×area(Lorenz) | Concentration: 0 = even, 1 = fully concentrated |
| MAD | mean(\|Observed-Expected\|) | Benford deviation — < 0.6 = conforming |

---

## APPENDIX B — Glossary of New Analytics Terms

| Term | Definition |
|---|---|
| **Benford's Law** | Statistical law stating the first digit of naturally occurring numbers follows a predictable distribution (1 appears ~30% of the time). Deviation suggests data fabrication. |
| **RFM Segmentation** | Customer scoring by Recency (days since last txn), Frequency (txn count) and Monetary (total amount). Used for risk profiling. |
| **Behavioral Baseline** | Per-customer rolling average and standard deviation computed over the past 30 days. Used to detect unusual individual transactions. |
| **Rule Co-occurrence** | The pattern of two or more detection rules triggering on the same transaction. High co-occurrence = fraud signature. |
| **Composite Risk Score** | A single numeric score (0–100) derived by summing the weights of all triggered rules for a transaction. |
| **Pareto Analysis** | Identifying what percentage of fraud cases cause 80% of the financial loss. Usually a small number of high-value cases. |
| **Seasonality Index** | A per-month ratio comparing the actual fraud rate to the average monthly fraud rate. >1.0 = above-average fraud month. |
| **Coefficient of Variation** | Standard deviation divided by mean × 100. Measures relative variability — allows comparing channels with different average amounts. |
| **Card-Testing Pattern** | A fraud technique where stolen cards are tested with small, increasing amounts before a large fraudulent charge. |
| **Transaction Velocity** | The rate of transactions per unit of time per customer. Unusually high velocity suggests automated fraud tools. |
| **Gini Coefficient** | A measure of statistical inequality. Applied to geographic fraud loss to indicate how concentrated losses are across states. |
| **Moving Average** | A smoothed average computed over a rolling window (e.g., 7-day, 30-day). Used to reveal trends in noisy daily data. |

---

*Document prepared for: Bank Fraud Detection & Transaction Analytics System*  
*All enhancements strictly within Data Analytics and Statistics scope — No Machine Learning*  
*Technology: Python · Pandas · NumPy · Streamlit · Plotly*
