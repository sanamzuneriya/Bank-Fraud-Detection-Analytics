"""
Dataset Generator — creates a realistic 10,000-row banking transaction CSV.
Run this once: python modules/generate_dataset.py
"""

import pandas as pd
import numpy as np
import random
import os
from datetime import datetime, timedelta

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Geography ────────────────────────────────────────────────────────────────
STATE_CITY_AREA = {
    "Maharashtra": {
        "Mumbai": ["Andheri", "Bandra", "Dadar", "Kurla", "Thane", "Borivali", "Worli", "Lower Parel"],
        "Pune": ["Kothrud", "Wakad", "Hinjewadi", "Shivajinagar", "Koregaon Park", "Viman Nagar"],
        "Nagpur": ["Sitabuldi", "Dharampeth", "Gandhibagh", "Sadar", "Trimurti Nagar"],
    },
    "Delhi": {
        "New Delhi": ["Connaught Place", "Lajpat Nagar", "Karol Bagh", "Rohini", "Dwarka", "Saket"],
        "Noida": ["Sector 18", "Sector 62", "Sector 44", "Greater Noida", "Sector 15"],
        "Gurgaon": ["DLF Phase 1", "Sector 29", "MG Road", "Cyber City", "Sohna Road"],
    },
    "Karnataka": {
        "Bangalore": ["Koramangala", "Whitefield", "Indiranagar", "JP Nagar", "Electronic City", "Jayanagar"],
        "Mysore": ["Vijayanagar", "Nazarbad", "Gokulam", "Kuvempunagar"],
        "Hubli": ["Deshpande Nagar", "Vidyanagar", "Gokul Road"],
    },
    "Tamil Nadu": {
        "Chennai": ["T Nagar", "Anna Nagar", "Velachery", "OMR", "Adyar", "Chromepet", "Porur"],
        "Coimbatore": ["RS Puram", "Gandhipuram", "Peelamedu", "Saibaba Colony"],
        "Madurai": ["Anna Nagar", "Tallakulam", "Narimedu"],
    },
    "Telangana": {
        "Hyderabad": ["Banjara Hills", "Jubilee Hills", "HITEC City", "Kukatpally", "Madhapur", "Secunderabad"],
        "Warangal": ["Hanamkonda", "Kazipet", "Hunter Road"],
    },
    "Gujarat": {
        "Ahmedabad": ["Navrangpura", "Satellite", "Bopal", "Vastrapur", "Maninagar", "CG Road"],
        "Surat": ["Adajan", "Vesu", "Piplod", "Katargam", "Ring Road"],
        "Vadodara": ["Alkapuri", "Fatehgunj", "Gotri", "Manjalpur"],
    },
    "Rajasthan": {
        "Jaipur": ["Malviya Nagar", "Vaishali Nagar", "C Scheme", "Mansarovar", "Bani Park"],
        "Jodhpur": ["Sardarpura", "Shastri Nagar", "Paota"],
    },
    "West Bengal": {
        "Kolkata": ["Park Street", "Salt Lake", "New Town", "Howrah", "Jadavpur", "Ballygunge"],
        "Durgapur": ["Bidhannagar", "City Centre", "Benachity"],
    },
    "Uttar Pradesh": {
        "Lucknow": ["Gomti Nagar", "Hazratganj", "Aliganj", "Indira Nagar", "Alambagh"],
        "Kanpur": ["Civil Lines", "Kidwai Nagar", "Kalyanpur"],
        "Agra": ["Sadar", "Kamla Nagar", "Shahganj"],
    },
    "Punjab": {
        "Chandigarh": ["Sector 17", "Sector 22", "Sector 35", "Industrial Area"],
        "Ludhiana": ["Model Town", "BRS Nagar", "Sarabha Nagar"],
        "Amritsar": ["Lawrence Road", "Ranjit Avenue", "Green Avenue"],
    },
}

TRANSACTION_TYPES = ["UPI", "ATM", "Debit Card", "Credit Card", "Net Banking",
                     "Mobile Banking", "NEFT", "IMPS", "RTGS"]

MERCHANTS = [
    "Amazon India", "Flipkart", "Swiggy", "Zomato", "BigBasket", "Nykaa",
    "HDFC Bank ATM", "SBI ATM", "ICICI ATM", "Axis Bank ATM",
    "Reliance Retail", "DMart", "Myntra", "MakeMyTrip", "Paytm Mall",
    "Ola", "Uber", "BookMyShow", "Hotstar", "Netflix India",
    "Jio Recharge", "Airtel Recharge", "BSNL", "Electricity Board",
    "Municipal Corporation", "LIC Insurance", "HDFC Insurance",
    "PhonePe Merchant", "Google Pay Merchant", "PayU Merchant",
    "Local Grocery Store", "Medical Store", "Petrol Pump",
    "Railway Booking", "Air India", "IndiGo Airlines",
    "Unknown Merchant", "Overseas Transfer", "Crypto Exchange",
]

FRAUD_REASONS = [
    "High-value transaction above threshold",
    "Multiple rapid transactions",
    "Unusual location activity",
    "Repeated failed transactions",
    "Suspicious ATM withdrawal",
    "Multiple accounts same device",
    "Late-night high-value transaction",
    "Transaction exceeds account balance",
    "Identical repeated transaction amounts",
    "Unusual transaction frequency",
    "Geographical distance anomaly",
    "Merchant pattern anomaly",
]

DEVICE_POOL = [f"DEV{str(i).zfill(5)}" for i in range(1, 2001)]
IP_POOL = [f"192.168.{random.randint(0,255)}.{random.randint(1,254)}" for _ in range(3000)]

START_DATE = datetime(2023, 1, 1)
END_DATE   = datetime(2024, 12, 31)


def random_date():
    delta = END_DATE - START_DATE
    return START_DATE + timedelta(seconds=random.randint(0, int(delta.total_seconds())))


def random_location():
    state = random.choice(list(STATE_CITY_AREA.keys()))
    city  = random.choice(list(STATE_CITY_AREA[state].keys()))
    area  = random.choice(STATE_CITY_AREA[state][city])
    pin   = str(random.randint(100000, 999999))
    return state, city, area, pin


def generate_transactions(n: int = 10500) -> pd.DataFrame:
    rows = []
    customer_ids  = [f"CUST{str(i).zfill(6)}" for i in range(1, 1201)]
    account_ids   = [f"ACC{str(i).zfill(7)}"  for i in range(1, 1201)]
    # Map customer → account (1-to-1 mostly, some share)
    cust_acc = {cid: aid for cid, aid in zip(customer_ids, account_ids)}

    # Assign devices — some customers share devices (fraud pattern)
    cust_device = {}
    for cid in customer_ids:
        if random.random() < 0.08:  # 8% share a device with another
            cust_device[cid] = random.choice(DEVICE_POOL[:50])  # small pool → collisions
        else:
            cust_device[cid] = random.choice(DEVICE_POOL)

    # Account balances
    cust_balance = {cid: round(random.uniform(5000, 500000), 2) for cid in customer_ids}

    for i in range(1, n + 1):
        txn_dt   = random_date()
        cust_id  = random.choice(customer_ids)
        acc_id   = cust_acc[cust_id]
        balance  = cust_balance[cust_id]
        txn_type = random.choice(TRANSACTION_TYPES)
        merchant = random.choice(MERCHANTS)

        # Amount distribution — realistic long tail
        amount_roll = random.random()
        if amount_roll < 0.55:
            amount = round(random.uniform(10, 5000), 2)
        elif amount_roll < 0.80:
            amount = round(random.uniform(5000, 50000), 2)
        elif amount_roll < 0.95:
            amount = round(random.uniform(50000, 200000), 2)
        else:
            amount = round(random.uniform(200000, 2000000), 2)

        state, city, area, pin = random_location()
        cust_state, cust_city, cust_area, _ = random_location()

        device_id  = cust_device[cust_id]
        ip_address = random.choice(IP_POOL)

        # Status — 92% success, 8% fail
        txn_status = "Success" if random.random() < 0.92 else "Failed"

        # Fraud labelling — ~8% confirmed fraud, ~5% suspicious
        fraud_roll = random.random()
        if fraud_roll < 0.08:
            fraud_status   = "Fraud"
            fraud_reason   = random.choice(FRAUD_REASONS)
            recovery_roll  = random.random()
            if recovery_roll < 0.45:
                recovery_status  = "Recovered"
                recovered_amount = round(amount * random.uniform(0.6, 1.0), 2)
            elif recovery_roll < 0.65:
                recovery_status  = "Partial Recovery"
                recovered_amount = round(amount * random.uniform(0.1, 0.59), 2)
            else:
                recovery_status  = "Unrecovered"
                recovered_amount = 0.0
        elif fraud_roll < 0.13:
            fraud_status     = "Suspicious"
            fraud_reason     = random.choice(FRAUD_REASONS)
            recovery_status  = "Under Review"
            recovered_amount = 0.0
        else:
            fraud_status     = "Genuine"
            fraud_reason     = ""
            recovery_status  = "N/A"
            recovered_amount = 0.0

        rows.append({
            "Transaction_ID"       : f"TXN{str(i).zfill(7)}",
            "Customer_ID"          : cust_id,
            "Account_ID"           : acc_id,
            "Transaction_Date"     : txn_dt.strftime("%Y-%m-%d"),
            "Transaction_Time"     : txn_dt.strftime("%H:%M:%S"),
            "Transaction_Amount"   : amount,
            "Transaction_Type"     : txn_type,
            "Merchant_Name"        : merchant,
            "Customer_Location"    : f"{cust_city}, {state}",
            "Transaction_Location" : f"{city}, {state}",
            "Area"                 : area,
            "City"                 : city,
            "State"                : state,
            "PIN_Code"             : pin,
            "Transaction_Status"   : txn_status,
            "Account_Balance"      : balance,
            "Device_ID"            : device_id,
            "IP_Address"           : ip_address,
            "Fraud_Status"         : fraud_status,
            "Recovery_Status"      : recovery_status,
            "Recovered_Amount"     : recovered_amount,
            "Fraud_Reason"         : fraud_reason,
        })

    df = pd.DataFrame(rows)

    # Inject realistic noise — missing values, duplicates, negatives
    noise_idx = random.sample(range(len(df)), int(len(df) * 0.015))
    df.loc[noise_idx[:len(noise_idx)//3], "Merchant_Name"] = np.nan
    df.loc[noise_idx[len(noise_idx)//3: 2*len(noise_idx)//3], "PIN_Code"] = np.nan
    df.loc[noise_idx[2*len(noise_idx)//3:], "Account_Balance"] = np.nan

    # A few duplicate rows
    dup_idx = random.sample(range(len(df)), 30)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

    # Sort by date
    df = df.sort_values("Transaction_Date").reset_index(drop=True)
    return df


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "sample_transactions.csv")
    df = generate_transactions(10500)
    df.to_csv(path, index=False)
    print(f"Dataset saved -> {path}  |  Rows: {len(df)}")
    print(df["Fraud_Status"].value_counts())
