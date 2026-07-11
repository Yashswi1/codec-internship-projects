"""
generate_data.py
----------------
Generates a realistic, synthetic credit-card-transaction dataset for
fraud detection, styled after the well-known Kaggle "Credit Card Fraud
Detection" dataset (anonymized PCA-style features V1-V10, Amount, Time,
and a heavily imbalanced Class label).

Why synthetic data?
This keeps the project fully reproducible and offline-runnable while
preserving the two things that make fraud detection hard in real life:
  - Severe class imbalance (~0.5% fraud)
  - Fraud transactions that overlap with, but are statistically
    distinguishable from, normal transactions

If you have the real Kaggle creditcard.csv, you can drop it into
data/fraud_data.csv with matching column names and skip this script.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N_NORMAL = 20000
N_FRAUD = 120  # ~0.6% fraud rate, similar to real-world data


def generate_fraud_data():
    n_features = 10  # V1..V10 (PCA-style anonymized features)

    # Normal transactions: centered near 0, small spread
    normal = np.random.normal(loc=0, scale=1, size=(N_NORMAL, n_features))
    normal_amount = np.random.exponential(scale=60, size=N_NORMAL).clip(1, 2000)
    normal_time = np.random.uniform(0, 172800, size=N_NORMAL)  # 2 days in seconds

    # Fraudulent transactions: shifted mean + higher variance in a subset
    # of features (mimics unusual spending patterns), often larger or very
    # small "testing" amounts, and clustered at odd hours.
    # The shift is deliberately modest (not a huge gap) so the classes
    # overlap the way real fraud data does -- otherwise every model
    # scores a suspiciously perfect 1.0 AUC.
    fraud = np.random.normal(loc=0, scale=1.3, size=(N_FRAUD, n_features))
    fraud[:, :4] += np.random.normal(loc=1.3, scale=1.4, size=(N_FRAUD, 4))
    fraud[:, 4:7] += np.random.normal(loc=-1.0, scale=1.6, size=(N_FRAUD, 3))
    fraud_amount = np.concatenate([
        np.random.uniform(300, 2500, size=N_FRAUD // 2),   # large purchases
        np.random.uniform(1, 8, size=N_FRAUD - N_FRAUD // 2)  # card-testing micro-charges
    ])
    np.random.shuffle(fraud_amount)
    fraud_time = np.random.uniform(0, 172800, size=N_FRAUD)

    cols = [f"V{i}" for i in range(1, n_features + 1)]
    df_normal = pd.DataFrame(normal, columns=cols)
    df_normal["Amount"] = normal_amount.round(2)
    df_normal["Time"] = normal_time.round(1)
    df_normal["Class"] = 0

    df_fraud = pd.DataFrame(fraud, columns=cols)
    df_fraud["Amount"] = fraud_amount.round(2)
    df_fraud["Time"] = fraud_time.round(1)
    df_fraud["Class"] = 1

    df = pd.concat([df_normal, df_fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_fraud_data()
    out_path = "data/fraud_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(f"Fraud rate: {(df['Class'] == 1).mean():.3%}")
