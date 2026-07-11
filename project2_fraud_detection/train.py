"""
train.py
--------
End-to-end pipeline for Fraud Detection in financial transactions:
 1. Load data (highly imbalanced: ~0.5% fraud)
 2. Unsupervised anomaly detection baseline: Isolation Forest
 3. Supervised approach: SMOTE-balanced Random Forest
 4. Evaluate both with F1-score and ROC-AUC (accuracy is misleading here)
 5. Save plots + best model

Run:
    python generate_data.py
    python train.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    f1_score, roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report, average_precision_score
)
from imblearn.over_sampling import SMOTE

sns.set_style("whitegrid")
os.makedirs("outputs", exist_ok=True)
RANDOM_STATE = 42


def load_data(path="data/fraud_data.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python generate_data.py` first "
            "(or drop the real Kaggle creditcard.csv into data/fraud_data.csv)."
        )
    return pd.read_csv(path)


def main():
    print("Loading data...")
    df = load_data()
    fraud_rate = df["Class"].mean()
    print(f"Loaded {len(df)} rows. Fraud rate: {fraud_rate:.3%}")

    X = df.drop(columns=["Class"])
    y = df["Class"]

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    results = []
    roc_data = {}
    pr_data = {}

    # ---------------------------------------------------------------
    # 1. Unsupervised baseline: Isolation Forest (no labels used to fit)
    # ---------------------------------------------------------------
    print("\n=== Isolation Forest (unsupervised anomaly detection) ===")
    iso = IsolationForest(
        n_estimators=200, contamination=fraud_rate, random_state=RANDOM_STATE
    )
    iso.fit(X_train)
    # decision_function: higher = more normal. Flip sign so higher = more anomalous.
    iso_scores = -iso.decision_function(X_test)
    iso_pred = (iso.predict(X_test) == -1).astype(int)  # -1 = anomaly/fraud

    iso_f1 = f1_score(y_test, iso_pred)
    iso_auc = roc_auc_score(y_test, iso_scores)
    iso_ap = average_precision_score(y_test, iso_scores)
    print(classification_report(y_test, iso_pred, target_names=["Legit", "Fraud"]))
    print(f"ROC-AUC: {iso_auc:.4f} | Avg Precision: {iso_ap:.4f}")

    results.append({"Model": "Isolation Forest (unsupervised)", "F1": iso_f1,
                     "ROC_AUC": iso_auc, "Avg_Precision": iso_ap})
    roc_data["Isolation Forest"] = roc_curve(y_test, iso_scores)[:2]
    pr_data["Isolation Forest"] = precision_recall_curve(y_test, iso_scores)[:2]

    # ---------------------------------------------------------------
    # 2. Supervised approach: SMOTE + Random Forest
    # ---------------------------------------------------------------
    print("\n=== Random Forest + SMOTE (supervised) ===")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE, train class balance:\n{y_train_res.value_counts(normalize=True)}")

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10, class_weight=None, random_state=RANDOM_STATE
    )
    rf.fit(X_train_res, y_train_res)
    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]

    rf_f1 = f1_score(y_test, rf_pred)
    rf_auc = roc_auc_score(y_test, rf_proba)
    rf_ap = average_precision_score(y_test, rf_proba)
    print(classification_report(y_test, rf_pred, target_names=["Legit", "Fraud"]))
    print(f"ROC-AUC: {rf_auc:.4f} | Avg Precision: {rf_ap:.4f}")

    results.append({"Model": "Random Forest + SMOTE (supervised)", "F1": rf_f1,
                     "ROC_AUC": rf_auc, "Avg_Precision": rf_ap})
    roc_data["Random Forest + SMOTE"] = roc_curve(y_test, rf_proba)[:2]
    pr_data["Random Forest + SMOTE"] = precision_recall_curve(y_test, rf_proba)[:2]

    # ---------------------------------------------------------------
    # Save comparison + plots
    # ---------------------------------------------------------------
    results_df = pd.DataFrame(results)
    print("\n=== Model Comparison ===")
    print(results_df.to_string(index=False))
    results_df.to_csv("outputs/model_comparison.csv", index=False)

    plt.figure(figsize=(7, 6))
    for name, (fpr, tpr) in roc_data.items():
        auc_val = results_df.loc[results_df.Model.str.contains(name.split(" (")[0]), "ROC_AUC"].values
        auc_val = auc_val[0] if len(auc_val) else float("nan")
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Fraud Detection")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/roc_curves.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 6))
    for name, (prec, rec) in pr_data.items():
        plt.plot(rec, prec, label=name)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves - Fraud Detection\n(more informative than ROC under heavy imbalance)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/precision_recall_curves.png", dpi=150)
    plt.close()

    cm = confusion_matrix(y_test, rf_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
                xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
    plt.title("Confusion Matrix - Random Forest + SMOTE")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.close()

    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
    plt.figure(figsize=(7, 6))
    importances.plot(kind="barh", color="crimson")
    plt.title("Feature Importance - Random Forest")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=150)
    plt.close()

    joblib.dump(rf, "outputs/best_fraud_model.pkl")
    joblib.dump(iso, "outputs/isolation_forest.pkl")
    joblib.dump(scaler, "outputs/scaler.pkl")

    # Save the held-out test set (scaled features + true label + RF score)
    # so the dashboard can do live threshold tuning without retraining.
    test_export = X_test.copy()
    test_export["Class"] = y_test.values
    test_export["rf_score"] = rf_proba
    test_export.to_csv("outputs/test_set_scored.csv", index=False)

    print("\nSaved: outputs/model_comparison.csv, roc_curves.png, precision_recall_curves.png, "
          "confusion_matrix.png, feature_importance.png, best_fraud_model.pkl, isolation_forest.pkl")


if __name__ == "__main__":
    main()
