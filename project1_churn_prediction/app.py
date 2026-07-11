"""
app.py — Customer Churn Prediction Dashboard ("Churn Radar")
=============================================================
A Streamlit web app with three real workflows:
  1. Predict — score a single customer via a form, see risk gauge + drivers
  2. Batch Scoring — upload a CSV of customers, get risk-ranked results back
  3. Model Insights — compare models, see ROC curve & feature importance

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

st.set_page_config(
    page_title="Churn Radar",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURE_COLS = [
    "SeniorCitizen", "Partner", "Dependents", "tenure", "Contract",
    "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
    "InternetService", "TechSupport", "OnlineSecurity", "SupportCalls",
]


# ---------------------------------------------------------------------------
# Data / model bootstrap — trains automatically on first run, then caches
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def ensure_trained():
    if not os.path.exists("outputs/best_churn_model.pkl") or not os.path.exists("data/churn_data.csv"):
        with st.spinner("First run: generating data and training models (~20s)..."):
            if not os.path.exists("data/churn_data.csv"):
                subprocess.run([sys.executable, "generate_data.py"], check=True)
            subprocess.run([sys.executable, "train.py"], check=True)
    model = joblib.load("outputs/best_churn_model.pkl")
    scaler = joblib.load("outputs/scaler.pkl")
    encoders = joblib.load("outputs/encoders.pkl")
    comparison = pd.read_csv("outputs/model_comparison.csv")
    return model, scaler, encoders, comparison


@st.cache_data(show_spinner=False)
def load_reference_data():
    return pd.read_csv("data/churn_data.csv")


def preprocess_for_inference(df_raw, scaler, encoders):
    df = df_raw.copy()
    for col, le in encoders.items():
        if col in df.columns:
            df[col] = df[col].astype(str).map(
                lambda v, le=le: le.transform([v])[0] if v in le.classes_ else -1
            )
    numeric_cols = [c for c in FEATURE_COLS if c not in encoders]
    df = df[FEATURE_COLS]
    df[numeric_cols] = scaler.transform(df[numeric_cols])
    return df


model, scaler, encoders, comparison_df = ensure_trained()
ref_df = load_reference_data()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("📡 Churn Radar")
st.sidebar.caption("AI-powered customer retention intelligence")
page = st.sidebar.radio("Navigate", ["🎯 Predict", "📂 Batch Scoring", "📊 Model Insights"])

st.sidebar.markdown("---")
best_row = comparison_df.sort_values("ROC_AUC", ascending=False).iloc[0]
st.sidebar.success(f"Model ready: **{best_row['Model']}**")
st.sidebar.metric("ROC-AUC", f"{best_row['ROC_AUC']:.3f}")
st.sidebar.caption(f"Trained on {len(ref_df):,} customers")

# ---------------------------------------------------------------------------
# PAGE 1 — Predict
# ---------------------------------------------------------------------------
if page == "🎯 Predict":
    st.title("🎯 Score a Customer")
    st.caption("Fill in the profile below to get a live churn-risk prediction.")

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
        with c2:
            monthly = st.slider("Monthly Charges ($)", 18, 120, 65)
            total = st.number_input("Total Charges ($)", 0.0, 10000.0, float(monthly * max(tenure, 1)))
            support_calls = st.slider("Support Calls (last cycle)", 0, 10, 1)
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        with c3:
            tech_support = st.selectbox("Tech Support", ["Yes", "No"])
            online_sec = st.selectbox("Online Security", ["Yes", "No"])
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Has Partner", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents", ["Yes", "No"])

        submitted = st.form_submit_button("✨ Score customer", use_container_width=True)

    if submitted:
        row = pd.DataFrame([{
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner, "Dependents": dependents, "tenure": tenure,
            "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": total, "InternetService": internet,
            "TechSupport": tech_support, "OnlineSecurity": online_sec, "SupportCalls": support_calls,
        }])
        X = preprocess_for_inference(row, scaler, encoders)
        prob = model.predict_proba(X)[0, 1]

        colA, colB = st.columns([1, 1.4])
        with colA:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(prob * 100, 1),
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#4d9dff"},
                    "steps": [
                        {"range": [0, 35], "color": "#d4f5e2"},
                        {"range": [35, 60], "color": "#ffe9c2"},
                        {"range": [60, 100], "color": "#ffd4d4"},
                    ],
                },
            ))
            fig.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)

            if prob >= 0.6:
                st.error("🔴 HIGH RISK")
            elif prob >= 0.35:
                st.warning("🟡 MEDIUM RISK")
            else:
                st.success("🟢 LOW RISK")

        with colB:
            st.subheader("🔍 Key risk factors for this customer")
            drivers = []
            if contract == "Month-to-month":
                drivers.append("⚠️ Month-to-month contract — easiest to cancel")
            if tenure < 12:
                drivers.append("⚠️ Low tenure — newer customers churn more")
            if support_calls >= 3:
                drivers.append(f"⚠️ {support_calls} recent support calls — friction signal")
            if tech_support == "No":
                drivers.append("⚠️ No tech support add-on")
            if internet == "Fiber optic":
                drivers.append("⚠️ Fiber optic customers show higher churn in this data")
            if payment == "Electronic check":
                drivers.append("⚠️ Electronic check payers churn more often")
            if not drivers:
                drivers.append("✅ No major red flags — profile looks stable")
            for d in drivers:
                st.markdown(f"- {d}")

            st.subheader("💡 Suggested action")
            if prob >= 0.6:
                st.error("Proactive retention offer recommended — high cancellation risk.")
            elif prob >= 0.35:
                st.warning("Monitor and consider a loyalty touchpoint in the next cycle.")
            else:
                st.success("No action needed — low risk profile.")

# ---------------------------------------------------------------------------
# PAGE 2 — Batch Scoring
# ---------------------------------------------------------------------------
elif page == "📂 Batch Scoring":
    st.title("📂 Batch Scoring")
    st.caption("Upload a CSV to score many customers at once, ranked by risk.")

    with st.expander("📋 Expected columns"):
        st.code(", ".join(FEATURE_COLS))

    up = st.file_uploader("Upload customer CSV", type=["csv"])
    use_sample = st.button("🎲 Or use a sample of 25 customers from the training set")

    df_batch = None
    if up is not None:
        df_batch = pd.read_csv(up)
    elif use_sample:
        df_batch = ref_df.drop(columns=["Churn", "customerID"], errors="ignore").sample(25, random_state=1)

    if df_batch is not None:
        try:
            X = preprocess_for_inference(df_batch, scaler, encoders)
            probs = model.predict_proba(X)[:, 1]
            out = df_batch.copy()
            out["Churn_Probability"] = probs.round(3)
            out["Risk"] = pd.cut(probs, [0, 0.35, 0.6, 1.0], labels=["Low", "Medium", "High"])
            out = out.sort_values("Churn_Probability", ascending=False)

            c1, c2, c3 = st.columns(3)
            c1.metric("👥 Customers scored", len(out))
            c2.metric("🔴 High risk", int((out["Risk"] == "High").sum()))
            c3.metric("📈 Avg. churn probability", f"{probs.mean():.1%}")

            fig = px.histogram(out, x="Churn_Probability", nbins=20, color="Risk",
                                color_discrete_map={"Low": "#4dd68c", "Medium": "#ffb84d", "High": "#ff6b6b"})
            fig.update_layout(height=320, margin=dict(t=30), legend_title="Risk")
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("🏆 Ranked results")
            st.dataframe(out, use_container_width=True, height=380)
            st.download_button("⬇ Download scored CSV", out.to_csv(index=False),
                                "churn_scores.csv", "text/csv")
        except Exception as e:
            st.error(f"Couldn't score this file — check that columns match. Details: {e}")

# ---------------------------------------------------------------------------
# PAGE 3 — Model Insights
# ---------------------------------------------------------------------------
else:
    st.title("📊 Model Insights")
    st.caption("How the models were trained, compared, and evaluated.")

    st.subheader("🏁 Model comparison")
    st.dataframe(comparison_df, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("📈 ROC curves")
        if os.path.exists("outputs/roc_curves.png"):
            st.image("outputs/roc_curves.png", use_container_width=True)
    with c2:
        st.subheader("🌟 Feature importance")
        if os.path.exists("outputs/feature_importance.png"):
            st.image("outputs/feature_importance.png", use_container_width=True)

    st.subheader("🧮 Confusion matrix (best model)")
    if os.path.exists("outputs/confusion_matrix.png"):
        st.image("outputs/confusion_matrix.png", width=450)
