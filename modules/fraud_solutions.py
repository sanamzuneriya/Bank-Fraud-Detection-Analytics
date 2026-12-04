"""
fraud_solutions.py — rule-based Fraud Solution & Prevention Recommendation Engine.
"""

import pandas as pd

# ── Scenario definitions ──────────────────────────────────────────────────────
SCENARIOS = {
    "high_value": {
        "title"      : "HIGH-VALUE TRANSACTION",
        "department" : "Fraud Monitoring Department",
        "priority"   : "HIGH",
        "actions"    : [
            "Temporarily hold pending transactions where bank policy permits.",
            "Verify the customer through an authorised channel (OTP / branch visit).",
            "Notify the bank's fraud monitoring department immediately.",
            "Investigate the transaction purpose and legitimacy.",
            "Initiate a recovery process if fraud is confirmed.",
        ],
    },
    "rapid_transactions": {
        "title"      : "MULTIPLE RAPID TRANSACTIONS",
        "department" : "Transaction Monitoring Team",
        "priority"   : "HIGH",
        "actions"    : [
            "Flag the transaction pattern for immediate review.",
            "Recommend temporary transaction-rate restrictions on the account.",
            "Initiate customer identity verification via registered mobile / email.",
            "Review full transaction history for the past 24 hours.",
            "Escalate to fraud investigation if pattern persists.",
        ],
    },
    "geo_anomaly": {
        "title"      : "UNUSUAL GEOGRAPHICAL LOCATION ACTIVITY",
        "department" : "Risk & Compliance Team",
        "priority"   : "HIGH",
        "actions"    : [
            "Flag the geographical anomaly for investigation.",
            "Recommend step-up authentication (OTP / biometric).",
            "Notify the customer via official registered contact.",
            "Investigate recent login and device activity.",
            "Review international / out-of-state access patterns.",
        ],
    },
    "failed_repeated": {
        "title"      : "REPEATED FAILED TRANSACTIONS",
        "department" : "Account Security Team",
        "priority"   : "MEDIUM",
        "actions"    : [
            "Flag the repeated failure pattern.",
            "Recommend account security verification.",
            "Notify the security monitoring team.",
            "Review for possible unauthorised access or credential stuffing.",
            "Consider temporary account lock after threshold breaches.",
        ],
    },
    "atm_suspicious": {
        "title"      : "SUSPICIOUS ATM WITHDRAWAL PATTERN",
        "department" : "ATM Fraud Investigation Unit",
        "priority"   : "MEDIUM",
        "actions"    : [
            "Review ATM withdrawal history for the account.",
            "Verify customer identity against ATM camera records if available.",
            "Alert the ATM fraud investigation team.",
            "Initiate a formal investigation and document findings.",
            "Recommend card replacement if skimming is suspected.",
        ],
    },
    "shared_device": {
        "title"      : "MULTIPLE ACCOUNTS USING THE SAME DEVICE",
        "department" : "Digital Fraud Investigation Team",
        "priority"   : "HIGH",
        "actions"    : [
            "Flag the device for immediate investigation.",
            "Identify and audit all accounts linked to the device.",
            "Review transaction patterns across all linked accounts.",
            "Recommend additional authentication on all linked accounts.",
            "Escalate to cybercrime cell if organised fraud is suspected.",
        ],
    },
    "exceeds_balance": {
        "title"      : "TRANSACTION EXCEEDS ACCOUNT BALANCE",
        "department" : "Core Banking Operations",
        "priority"   : "HIGH",
        "actions"    : [
            "Block the transaction immediately as per core banking rules.",
            "Notify the customer of the declined transaction.",
            "Review for possible account balance manipulation.",
            "Investigate for overdraft fraud or system exploitation.",
            "Report to the operations audit team.",
        ],
    },
    "repeated_amount": {
        "title"      : "IDENTICAL REPEATED TRANSACTION AMOUNTS",
        "department" : "Transaction Analytics Team",
        "priority"   : "HIGH",
        "actions"    : [
            "Flag the pattern of identical amounts.",
            "Investigate for card-testing or automated fraud scripts.",
            "Recommend rate limiting on the account.",
            "Notify the merchant risk team if merchant is involved.",
            "Escalate if the pattern is consistent with structuring fraud.",
        ],
    },
    "late_night": {
        "title"      : "UNUSUAL LATE-NIGHT HIGH-VALUE TRANSACTION",
        "department" : "24×7 Fraud Monitoring Centre",
        "priority"   : "MEDIUM",
        "actions"    : [
            "Flag the transaction for review.",
            "Verify via registered mobile OTP before processing.",
            "Notify customer of late-night activity.",
            "Cross-check with customer's historical time-of-day patterns.",
            "Escalate to fraud monitoring if customer confirms no knowledge.",
        ],
    },
    "unusual_frequency": {
        "title"      : "UNUSUALLY FREQUENT TRANSACTIONS",
        "department" : "Transaction Monitoring Team",
        "priority"   : "MEDIUM",
        "actions"    : [
            "Flag the high-frequency pattern for review.",
            "Compare against the customer's historical daily volume.",
            "Notify the customer of unusual account activity.",
            "Recommend temporary daily transaction limit review.",
            "Investigate for account takeover or automated abuse.",
        ],
    },
    "same_merchant": {
        "title"      : "REPEATED SAME-MERCHANT TRANSACTIONS",
        "department" : "Merchant Risk Team",
        "priority"   : "MEDIUM",
        "actions"    : [
            "Flag the merchant repetition pattern.",
            "Verify the merchant's risk profile.",
            "Contact the customer to confirm intentional transactions.",
            "Investigate merchant for participation in fraud scheme.",
            "Escalate to merchant acquiring team if necessary.",
        ],
    },
    "amount_spike": {
        "title"      : "SUDDEN TRANSACTION AMOUNT SPIKE",
        "department" : "Behavioural Analytics Team",
        "priority"   : "MEDIUM",
        "actions"    : [
            "Flag the statistical amount anomaly.",
            "Compare with customer's 90-day average spending.",
            "Contact customer for verification.",
            "Investigate if spike aligns with other fraud indicators.",
            "Document the anomaly in the fraud case management system.",
        ],
    },
}

INVESTIGATION_STATUSES = [
    "New",
    "Under Investigation",
    "Customer Verification Pending",
    "Confirmed Fraud",
    "Resolved",
    "Closed",
]


def get_recommendations(row: pd.Series) -> list[dict]:
    """Return a list of scenario dicts applicable to a single transaction row."""
    rules_str = str(row.get("Detected_Rules", ""))
    if not rules_str:
        return []
    triggered = [r.strip() for r in rules_str.split(";") if r.strip()]
    recs = []
    for rule in triggered:
        if rule in SCENARIOS:
            recs.append({
                "scenario"      : SCENARIOS[rule]["title"],
                "rule_key"      : rule,
                "department"    : SCENARIOS[rule]["department"],
                "priority"      : SCENARIOS[rule]["priority"],
                "actions"       : SCENARIOS[rule]["actions"],
                "txn_id"        : row.get("Transaction_ID", ""),
                "customer_id"   : row.get("Customer_ID", ""),
                "amount"        : row.get("Transaction_Amount", 0),
                "category"      : row.get("Detection_Category", ""),
                "risk_priority" : row.get("Risk_Priority", ""),
            })
    return recs


def build_solution_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a flat solution table from all suspicious / fraud transactions
    that have triggered at least one rule.
    """
    flagged = df[df["Detected_Rules"] != ""].copy() if "Detected_Rules" in df.columns else pd.DataFrame()
    if flagged.empty:
        return pd.DataFrame()

    rows = []
    for _, row in flagged.iterrows():
        recs = get_recommendations(row)
        for rec in recs:
            rows.append({
                "Transaction_ID"       : rec["txn_id"],
                "Customer_ID"          : rec["customer_id"],
                "Amount"               : rec["amount"],
                "Detection_Category"   : rec["category"],
                "Fraud_Scenario"       : rec["scenario"],
                "Department"           : rec["department"],
                "Priority"             : rec["priority"],
                "Recommended_Actions"  : " | ".join(rec["actions"]),
                "Investigation_Status" : "New",
            })
    return pd.DataFrame(rows)
