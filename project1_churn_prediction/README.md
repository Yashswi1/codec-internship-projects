# Customer Churn Prediction

Predict which customers are likely to cancel a subscription/service, so a business can intervene (offers, outreach, support) before they leave.

## Problem
Customer churn is expensive: acquiring a new customer typically costs far more than retaining one. This project builds a model that flags high-risk customers using their usage patterns, contract type, billing details, and support-interaction history.

## Dataset
`generate_data.py` creates a realistic, synthetic telecom-style dataset (7,000 customers) with the same structure as the popular IBM Telco Customer Churn dataset: tenure, contract type, monthly/total charges, internet service, tech support, payment method, and support call history. Churn labels are generated from a probability model with realistic drivers (month-to-month contracts, fiber optic service, and frequent support calls all raise churn risk; tenure and tech support lower it), giving a ~33% churn rate similar to real Telco data.

> Have the real Kaggle "Telco Customer Churn" CSV? Drop it in as `data/churn_data.csv` with matching column names and skip `generate_data.py`.

## Approach
1. **Preprocessing** — label-encode categorical features, standard-scale numeric ones
2. **Imbalance handling** — SMOTE oversampling on the training set only (never on test data, to avoid leakage)
3. **Models compared** — Logistic Regression, Random Forest, Gradient Boosting
4. **Evaluation** — Accuracy, Precision, Recall, F1, ROC-AUC (accuracy alone is misleading with imbalanced classes)

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Gradient Boosting | 0.714 | 0.563 | 0.655 | 0.606 | **0.779** |
| Random Forest | 0.706 | 0.550 | 0.665 | 0.602 | 0.770 |
| Logistic Regression | 0.691 | 0.530 | 0.708 | 0.606 | 0.762 |

Gradient Boosting had the best ROC-AUC and was saved as the final model. Full numbers regenerate in `outputs/model_comparison.csv`.

**Top churn drivers** (see `outputs/feature_importance.png`): contract type, tenure, monthly charges, and number of support calls dominate — consistent with real-world churn research.

## Live dashboard (app.py)

Beyond the training script, this project ships a real **Streamlit web app** — not just notebooks/plots:

- **🎯 Predict** — score a single customer through a form, see a live risk gauge, the specific risk factors driving that score, and a recommended action
- **📂 Batch Scoring** — upload a CSV of customers (or try a built-in sample) and get back a risk-ranked, downloadable table
- **📊 Model Insights** — compare all three trained models, view ROC curves, confusion matrix, and feature importance

The app trains the model automatically the first time it runs (cached after that), so there's no manual setup step.

## Repo structure
```
project1_churn_prediction/
├── app.py                  # Streamlit dashboard (the UI)
├── generate_data.py        # builds the synthetic dataset
├── train.py                 # preprocessing, SMOTE, training, evaluation
├── requirements.txt
├── data/
│   └── churn_data.csv       # generated on first run
└── outputs/
    ├── model_comparison.csv
    ├── roc_curves.png
    ├── confusion_matrix.png
    ├── feature_importance.png
    └── best_churn_model.pkl
```

## How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```
That's it — the app trains itself on first launch and opens in your browser at `http://localhost:8501`.

(You can still run the pipeline standalone with `python generate_data.py && python train.py` if you just want the metrics/plots without the UI.)

## Deploying it live (free, for your GitHub/LinkedIn link)

1. Push this folder to a GitHub repo
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub
3. Point it at your repo and `app.py` — it builds and gives you a public URL in a couple of minutes
4. Share that live URL, not just the code — it's a much stronger thing to put on LinkedIn than a screenshot

## Possible extensions
- Hyperparameter tuning (GridSearchCV / Optuna)
- Try XGBoost/LightGBM and an LSTM on usage-over-time sequences
- Cost-sensitive threshold tuning (weigh false negatives by customer lifetime value)
- Deploy as a simple Streamlit app for a "churn risk score" lookup

---
*Built as part of a data science internship project.*
