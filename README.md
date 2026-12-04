# Bank Fraud Detection & Transaction Analytics System

A complete, professional-grade **Banking Fraud Detection and Transaction Analytics Platform** built with Python, Streamlit, Pandas, NumPy and Plotly — using **rule-based analytics only** (no Machine Learning).

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the application
```bash
streamlit run app.py
```

### 3. Load data and run detection
1. Navigate to **Data Management** in the sidebar.
2. Click **Load Sample Dataset** (auto-generates 10,500+ transactions).
3. Click **Run Cleaning Pipeline**.
4. Click **Run Fraud Detection**.
5. Explore all dashboard pages.

---

## 📁 Project Structure

```
bank_fraud_analytics/
├── app.py                        ← Main Streamlit application
├── requirements.txt
├── README.md
│
├── data/
│   ├── sample_transactions.csv   ← Auto-generated on first run
│   ├── cleaned_transactions.csv  ← Generated after cleaning
│   └── fraud_cases.csv           ← Generated after detection
│
├── modules/
│   ├── __init__.py
│   ├── generate_dataset.py       ← 10,500-row realistic dataset generator
│   ├── data_loader.py            ← Dataset loading & column mapping
│   ├── data_cleaning.py          ← Pandas/NumPy cleaning pipeline
│   ├── fraud_detection.py        ← Rule-based fraud detection engine
│   ├── transaction_analytics.py  ← Channel, volume & temporal analytics
│   ├── fraud_loss_analysis.py    ← Financial impact calculations
│   ├── geographical_analysis.py  ← State/city/area fraud intelligence
│   ├── customer_analysis.py      ← Per-customer analytics
│   ├── fraud_solutions.py        ← Recommendation engine
│   ├── case_management.py        ← Case registry & status management
│   ├── visualizations.py         ← Reusable Plotly chart builders
│   └── report_generation.py      ← CSV & Excel export utilities
│
└── assets/
    └── logo.png                  ← (optional branding)
```

---

## 🏦 Features

### Dashboard Pages
| Page | Description |
|---|---|
| 🏠 Executive Dashboard | KPI cards, trend charts, recent alerts |
| 📊 Transaction Analytics | Channel analysis, time trends, amount stats |
| 🔍 Fraud Detection Center | Confirmed fraud, suspicious & genuine tables |
| 💸 Fraud Loss Analysis | Gross/net loss, recovery, waterfall chart |
| 🗺️ Geographical Intelligence | State/city/area maps and rankings |
| 👤 Customer Analytics | Customer lookup, timeline, high-risk list |
| 📈 Fraud Pattern Analysis | Rule frequency, time patterns, comparisons |
| 🛡️ Fraud Solutions & Prevention | Rule-based recommendations per scenario |
| 📋 Fraud Case Management | Case search, status updates, notes |
| 🗂️ Data Management | Load, clean, configure & run detection |
| 📥 Reports & Downloads | CSV & Excel downloads for all modules |

### Fraud Detection Rules (12 Rules)
1. High-value transactions above configurable threshold
2. Multiple rapid transactions in short window
3. Repeated failed transactions
4. Unusually frequent daily transactions
5. Identical repeated transaction amounts
6. Late-night high-value transactions
7. Transaction exceeds account balance
8. Multiple accounts sharing the same device
9. Repeated transactions to the same merchant
10. Statistical amount spike (3σ above customer mean)
11. Suspicious ATM withdrawal patterns
12. (Geographical distance anomaly — based on dataset location fields)

### Classification Principle
> **Confirmed Fraud** = Fraud_Status == "Fraud" (dataset label / investigation result only)  
> **Suspicious** = Rule triggered BUT not confirmed fraud  
> **Genuine** = No rule triggered AND Fraud_Status == "Genuine"
>
> A rule flag alone **never** promotes a transaction to Confirmed Fraud.

---

## 📊 Dataset

The built-in dataset contains **10,500+ realistic transactions** with:
- 10 Indian states, 25+ cities, 100+ areas
- 9 transaction channels (UPI, ATM, Credit Card, etc.)
- ~8% confirmed fraud, ~5% suspicious, ~87% genuine
- Realistic long-tail amount distribution
- Noise injection (missing values, duplicates, negatives)

**Supported custom CSV columns:**
`Transaction_ID, Customer_ID, Account_ID, Transaction_Date, Transaction_Time, Transaction_Amount, Transaction_Type, Merchant_Name, Customer_Location, Transaction_Location, Area, City, State, PIN_Code, Transaction_Status, Account_Balance, Device_ID, IP_Address, Fraud_Status, Recovery_Status, Recovered_Amount, Fraud_Reason`

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11+ | Core language |
| Streamlit | Interactive web dashboard |
| Pandas | Data processing & analytics |
| NumPy | Statistical calculations |
| Plotly | Interactive visualisations |
| OpenPyXL | Excel report generation |

**No Machine Learning. No Deep Learning. No Neural Networks.**  
100% rule-based detection, statistical analysis and descriptive analytics.

---

## ⚠️ Disclaimer

This is a **demonstration and academic platform**. It does not perform real banking operations.  
No accounts are blocked, no funds are transferred, no customers are contacted.  
All recommendations are for authorised banking personnel review only.

---

*Built with IBM Bob — Python • Streamlit • Pandas • NumPy • Plotly*
