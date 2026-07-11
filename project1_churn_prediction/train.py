"""
train.py
--------
End-to-end pipeline for Customer Churn Prediction:
 1. Load data
 2. Preprocess (encode categoricals, scale numerics)
 3. Handle class imbalance with SMOTE
 4. Train Logistic Regression, Random Forest, and Gradient Boosting
 5. Evaluate & compare (Accuracy, Precision, Recall, F1, ROC-AUC)
 6. Save the best model + plots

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
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE

sns.set_style("whitegrid")
os.makedirs("outputs", exist_ok=True)

RANDOM_STATE = 42


def load_data(path="data/churn_data.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python generate_data.py` first "
            "(or drop your own churn_data.csv into data/)."
        )
    return pd.read_csv(path)


def preprocess(df):
    df = df.drop(columns=["customerID"])
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    numeric_cols = [c for c in df.columns if c not in categorical_cols + ["Churn"]]

    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    scaler = StandardScaler()
    X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

    return X, y, scaler, encoders


def evaluate_model(name, model, X_test, y_test, results):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    results.append({"Model": name, "Accuracy": acc, "Precision": prec,
                     "Recall": rec, "F1": f1, "ROC_AUC": auc})

    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
    print(f"ROC-AUC: {auc:.4f}")

    return y_pred, y_proba


def main():
    print("Loading data...")
    df = load_data()
    print(f"Loaded {len(df)} rows. Churn rate: {df['Churn'].eq('Yes').mean():.2%}")

    X, y, scaler, encoders = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    print(f"\nBefore SMOTE -> train class balance:\n{y_train.value_counts(normalize=True)}")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"\nAfter SMOTE -> train class balance:\n{y_train_res.value_counts(normalize=True)}")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }

    results = []
    roc_data = {}
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train_res, y_train_res)
        y_pred, y_proba = evaluate_model(name, model, X_test, y_test, results)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr)
        trained_models[name] = model

    results_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False)
    print("\n=== Model Comparison ===")
    print(results_df.to_string(index=False))
    results_df.to_csv("outputs/model_comparison.csv", index=False)

    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]
    print(f"\nBest model: {best_name}")

    # --- Plots ---
    plt.figure(figsize=(7, 6))
    for name, (fpr, tpr) in roc_data.items():
        auc_val = results_df.loc[results_df.Model == name, "ROC_AUC"].values[0]
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Churn Prediction Models")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/roc_curves.png", dpi=150)
    plt.close()

    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
    plt.title(f"Confusion Matrix - {best_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.close()

    if hasattr(best_model, "feature_importances_"):
        importances = pd.Series(best_model.feature_importances_, index=X.columns).sort_values()
        plt.figure(figsize=(7, 6))
        importances.plot(kind="barh", color="teal")
        plt.title(f"Feature Importance - {best_name}")
        plt.tight_layout()
        plt.savefig("outputs/feature_importance.png", dpi=150)
        plt.close()

    joblib.dump(best_model, "outputs/best_churn_model.pkl")
    joblib.dump(scaler, "outputs/scaler.pkl")
    joblib.dump(encoders, "outputs/encoders.pkl")

    print("\nSaved: outputs/model_comparison.csv, roc_curves.png, confusion_matrix.png, "
          "feature_importance.png, best_churn_model.pkl")


if __name__ == "__main__":
    main()
