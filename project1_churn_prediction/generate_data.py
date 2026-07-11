"""
generate_data.py
----------------
Generates a realistic, synthetic telecom-style customer churn dataset.

Why synthetic data?
Rather than depending on a specific external download, this script builds
a dataset with the same structure, feature relationships, and class
imbalance you'd see in real churn data (e.g. the popular IBM Telco
Customer Churn dataset). This makes the project fully reproducible and
runnable offline.

If you have access to a real dataset (e.g. Kaggle's "Telco Customer
Churn"), you can drop it in as data/churn_data.csv with matching column
names and skip this script entirely — train.py doesn't care where the
CSV came from.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N = 7000  # number of customers

def generate_churn_data(n=N):
    tenure = np.random.exponential(scale=24, size=n).clip(0, 72).astype(int)
    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.25, 0.20]
    )
    monthly_charges = np.random.normal(65, 30, size=n).clip(18, 120)
    internet_service = np.random.choice(
        ["DSL", "Fiber optic", "No"], size=n, p=[0.35, 0.45, 0.20]
    )
    tech_support = np.random.choice(["Yes", "No"], size=n, p=[0.4, 0.6])
    online_security = np.random.choice(["Yes", "No"], size=n, p=[0.35, 0.65])
    support_calls = np.random.poisson(1.5, size=n)
    paperless_billing = np.random.choice(["Yes", "No"], size=n, p=[0.6, 0.4])
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n, p=[0.35, 0.2, 0.22, 0.23]
    )
    senior_citizen = np.random.choice([0, 1], size=n, p=[0.84, 0.16])
    partner = np.random.choice(["Yes", "No"], size=n, p=[0.48, 0.52])
    dependents = np.random.choice(["Yes", "No"], size=n, p=[0.3, 0.7])
    total_charges = monthly_charges * tenure + np.random.normal(0, 50, size=n)
    total_charges = total_charges.clip(0, None)

    # ---- Build a churn probability that depends on real-world-like drivers ----
    churn_logit = (
        -1.6
        + 1.4 * (contract == "Month-to-month")
        + 0.5 * (contract == "One year")
        + 0.9 * (internet_service == "Fiber optic")
        + 0.6 * (payment_method == "Electronic check")
        - 0.9 * (tech_support == "Yes")
        - 0.7 * (online_security == "Yes")
        + 0.25 * support_calls
        - 0.035 * tenure
        + 0.01 * (monthly_charges - 65) / 10
        + 0.4 * (paperless_billing == "Yes")
        - 0.3 * (partner == "Yes")
        + np.random.normal(0, 0.6, size=n)  # noise
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churn = np.random.binomial(1, churn_prob)

    df = pd.DataFrame({
        "customerID": [f"CUST-{i:05d}" for i in range(n)],
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges.round(2),
        "TotalCharges": total_charges.round(2),
        "InternetService": internet_service,
        "TechSupport": tech_support,
        "OnlineSecurity": online_security,
        "SupportCalls": support_calls,
        "Churn": np.where(churn == 1, "Yes", "No"),
    })
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_churn_data()
    out_path = "data/churn_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(f"Churn rate: {(df['Churn'] == 'Yes').mean():.2%}")
