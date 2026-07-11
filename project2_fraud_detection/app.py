"""
app.py — Fraud Detection Dashboard ("Fraud Watch")
====================================================
A Streamlit web app with three real workflows:
  1. Overview — key stats, class imbalance, model comparison at a glance
  2. Batch Scoring — upload transactions, get fraud-ranked results
  3. Threshold Tuner — interactively trade off precision vs. recall on the
     held-out test set, the way a fraud-ops team would actually tune a
     model before deploying it

This version uses only native Streamlit components (no custom HTML/CSS
injection) for maximum compatibility across browsers and systems.

On first run, if no trained model exists yet, the app trains one
automatically (cached), so there's nothing to set up manually.

Run:
    streamlit run app.py
"""

import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(
    page_title="Fraud Watch",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def ensure_trained():
    if not os.path.exists("outputs/best_fraud_model.pkl") or not os.path.exists("data/fraud_data.csv"):
        with st.spinner("First run: generating data and training models (~20s)..."):
            if not os.path.exists("data/fraud_data.csv"):
                subprocess.run([sys.executable, "generate_data.py"], check=True)
            subprocess.run([sys.executable, "train.py"], check=True)
    rf = joblib.load("outputs/best_fraud_model.pkl")
    iso = joblib.load("outputs/isolation_forest.pkl")
    scaler = joblib.load("outputs/scaler.pkl")
    comparison = pd.read_csv("outputs/model_comparison.csv")
    test_set = pd.read_csv("outputs/test_set_scored.csv")
    return rf, iso, scaler, comparison, test_set


@st.cache_data(show_spinner=False)
def load_reference_data():
    return pd.read_csv("data/fraud_data.csv")


rf, iso, scaler, comparison_df, test_set = ensure_trained()
ref_df = load_reference_data()
FEATURE_COLS = [c for c in test_set.columns if c not in ("Class", "rf_score")]

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("🛡️ Fraud Watch")
st.sidebar.caption("Real-time transaction fraud intelligence")
page = st.sidebar.radio("Navigate", ["📊 Overview", "📂 Batch Scoring", "🎚️ Threshold Tuner"])

st.sidebar.markdown("---")
fraud_rate = ref_df["Class"].mean()
st.sidebar.success("Model ready: **Random Forest + SMOTE**")
st.sidebar.metric("Fraud rate in data", f"{fraud_rate:.2%}")
st.sidebar.caption(f"{len(ref_df):,} transactions analyzed")

# ---------------------------------------------------------------------------
# PAGE 1 — Overview
# ---------------------------------------------------------------------------
if page == "📊 Overview":
    st.title("🛡️ Fraud Detection Overview")
    st.caption("Comparing an unsupervised anomaly detector against a supervised classifier.")

    best = comparison_df.sort_values("ROC_AUC", ascending=False).iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🧾 Transactions analyzed", f"{len(ref_df):,}")
    c2.metric("🚨 Fraud rate", f"{fraud_rate:.2%}")
    c3.metric("🎯 Best model F1", f"{best['F1']:.3f}")
    c4.metric("📈 Best model ROC-AUC", f"{best['ROC_AUC']:.3f}")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🥊 Model comparison")
        st.dataframe(comparison_df, use_container_width=True)
        fig = px.bar(comparison_df, x="Model", y=["F1", "ROC_AUC", "Avg_Precision"], barmode="group",
                     color_discrete_sequence=["#e5484d", "#f5a524", "#4d9dff"])
        fig.update_layout(height=320, margin=dict(t=20), legend_title="")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("📉 Precision-Recall curves")
        if os.path.exists("outputs/precision_recall_curves.png"):
            st.image("outputs/precision_recall_curves.png", use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 2 — Batch Scoring
# ---------------------------------------------------------------------------
elif page == "📂 Batch Scoring":
    st.title("📂 Batch Transaction Scoring")
    st.caption("Upload a CSV of transactions to flag likely fraud.")

    with st.expander("📋 Expected columns"):
        st.code(", ".join(FEATURE_COLS))

    up = st.file_uploader("Upload transactions CSV", type=["csv"])
    use_sample = st.button("🎲 Or score a sample of 200 transactions")

    df_batch = None
    if up is not None:
        df_batch = pd.read_csv(up)
    elif use_sample:
        sample = ref_df.sample(200, random_state=7)
        df_batch = sample.drop(columns=["Class"])

    if df_batch is not None:
        try:
            X_scaled = pd.DataFrame(scaler.transform(df_batch[FEATURE_COLS]), columns=FEATURE_COLS)
            scores = rf.predict_proba(X_scaled)[:, 1]
            out = df_batch.copy()
            out["Fraud_Score"] = scores.round(4)
            out["Flag"] = np.where(scores >= 0.5, "🚩 FLAGGED", "clear")
            out = out.sort_values("Fraud_Score", ascending=False)

            n_flagged = (scores >= 0.5).sum()
            c1, c2, c3 = st.columns(3)
            c1.metric("🧾 Transactions scored", len(out))
            c2.metric("🚩 Flagged as fraud", int(n_flagged))
            c3.metric("🔺 Highest score", f"{scores.max():.3f}")

            fig = px.histogram(out, x="Fraud_Score", nbins=30, color_discrete_sequence=["#e5484d"])
            fig.add_vline(x=0.5, line_dash="dash", line_color="#f5a524", annotation_text="flag threshold")
            fig.update_layout(height=280, margin=dict(t=20))
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("🏆 Ranked results")
            st.dataframe(out, use_container_width=True, height=380)
            st.download_button("⬇ Download scored CSV", out.to_csv(index=False),
                                "fraud_scores.csv", "text/csv")
        except Exception as e:
            st.error(f"Couldn't score this file — check that columns match. Details: {e}")

# ---------------------------------------------------------------------------
# PAGE 3 — Threshold Tuner
# ---------------------------------------------------------------------------
else:
    st.title("🎚️ Threshold Tuner")
    st.caption(
        "Fraud teams rarely use the default 0.5 cutoff — they tune it based on the "
        "cost of a missed fraud vs. the cost of a false alarm. Try it live:"
    )

    threshold = st.slider("Flag transactions with fraud score ≥", 0.0, 1.0, 0.5, 0.01)

    y_true = test_set["Class"].values
    y_score = test_set["rf_score"].values
    y_pred = (y_score >= threshold).astype(int)

    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🎯 Precision", f"{prec:.3f}")
    c2.metric("🔎 Recall", f"{rec:.3f}")
    c3.metric("⚖️ F1 score", f"{f1:.3f}")
    c4.metric("🚩 Flagged transactions", int((y_pred == 1).sum()))

    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("🧭 What this threshold means")
        st.markdown(f"""
- **{tp} true frauds caught** out of {tp + fn} actual frauds in the test set
- **{fp} false alarms** — legitimate transactions incorrectly flagged
- **{fn} frauds missed** — the real cost of setting the bar too high
        """)
        if threshold < 0.3:
            st.warning("Low threshold: catches more fraud but generates a lot of false alarms for analysts to review.")
        elif threshold > 0.7:
            st.warning("High threshold: fewer false alarms, but more real fraud slips through undetected.")
        else:
            st.success("Balanced range — a reasonable starting point for most fraud-ops teams.")

    with c2:
        fig = go.Figure(data=go.Heatmap(
            z=[[tn, fp], [fn, tp]],
            x=["Predicted Legit", "Predicted Fraud"],
            y=["Actual Legit", "Actual Fraud"],
            text=[[tn, fp], [fn, tp]],
            texttemplate="%{text}",
            colorscale="Reds",
            showscale=False,
        ))
        fig.update_layout(title="Confusion matrix at this threshold", height=320, margin=dict(t=40))
        st.plotly_chart(fig, use_container_width=True)
