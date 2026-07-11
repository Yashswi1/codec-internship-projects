# Fraud Detection System

Detect fraudulent financial transactions in a dataset where fraud is extremely rare (under 1% of all transactions) — a classic "needle in a haystack" problem in finance and payments.

## Problem
Fraudulent transactions are rare but costly, and models trained naively on imbalanced data tend to just predict "not fraud" for everything and still get 99%+ accuracy while catching zero fraud. This project compares an **unsupervised anomaly-detection baseline** against a **supervised, imbalance-aware classifier**, and evaluates both with metrics that actually matter for imbalanced problems (F1, ROC-AUC, Precision-Recall AUC) instead of raw accuracy.

## Dataset
`generate_data.py` creates a synthetic transaction dataset styled after the well-known Kaggle "Credit Card Fraud Detection" dataset: anonymized PCA-style features (`V1`-`V10`), `Amount`, `Time`, and a binary `Class` label, with a ~0.6% fraud rate matching real-world card fraud data. Fraudulent transactions are generated with a *deliberately modest* statistical shift from normal ones (not a huge, unrealistic gap) so the problem stays genuinely hard, the way real fraud data is.

> Have the real Kaggle `creditcard.csv`? Drop it in as `data/fraud_data.csv` (same column names) and skip `generate_data.py`.

## Approach
1. **Isolation Forest** (unsupervised) — learns what "normal" looks like and flags outliers, without ever seeing fraud labels during training. This mirrors real-world deployments where labeled fraud is scarce or delayed.
2. **Random Forest + SMOTE** (supervised) — oversamples the minority (fraud) class in training only, then trains a classifier with full label information.
3. Both are evaluated on the same held-out test set using **F1, ROC-AUC, and Average Precision** (the last is the most informative under heavy class imbalance).

## Results

| Model | F1 | ROC-AUC | Avg. Precision |
|---|---|---|---|
| Isolation Forest (unsupervised) | 0.586 | 0.988 | 0.707 |
| **Random Forest + SMOTE (supervised)** | **0.676** | **0.996** | **0.755** |

The supervised model clearly outperforms the unsupervised baseline once labels are available — but the Isolation Forest result shows a reasonable fraud-detection signal can still be recovered *without* any labeled fraud examples, which matters in practice since confirmed fraud labels are often delayed by weeks.

See `outputs/precision_recall_curves.png` — under this level of class imbalance, precision-recall curves tell a more honest story than ROC curves alone.

## Live dashboard (app.py)

This ships as a real **Streamlit web app**, not just a script:

- **📊 Overview** — key stats, class imbalance, and a head-to-head of the unsupervised vs. supervised models
- **📂 Batch Scoring** — upload a transactions CSV (or try a built-in sample) and get back fraud-ranked, downloadable results
- **🎚️ Threshold Tuner** — a live slider that recomputes precision/recall/F1 and the confusion matrix on the held-out test set as you move the fraud-flag cutoff, the way a real fraud-ops team tunes a model before deployment

The app trains itself automatically on first run (cached after that).

## Repo structure
```
project2_fraud_detection/
├── app.py                       # Streamlit dashboard (the UI)
├── generate_data.py             # builds the synthetic dataset
├── train.py                      # Isolation Forest + SMOTE/RF pipeline
├── requirements.txt
├── data/
│   └── fraud_data.csv            # generated on first run
└── outputs/
    ├── model_comparison.csv
    ├── roc_curves.png
    ├── precision_recall_curves.png
    ├── confusion_matrix.png
    ├── feature_importance.png
    ├── test_set_scored.csv       # powers the live threshold tuner
    ├── best_fraud_model.pkl
    └── isolation_forest.pkl
```

## How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```
The app trains itself on first launch and opens at `http://localhost:8501`.

(You can still run `python generate_data.py && python train.py` standalone if you just want the metrics/plots without the UI.)

## Deploying it live (free, for your GitHub/LinkedIn link)

1. Push this folder to a GitHub repo
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub
3. Point it at your repo and `app.py` — it builds and gives you a public URL in a couple of minutes
4. Share that live URL, not just the code — it's a much stronger thing to put on LinkedIn than a screenshot

## Possible extensions
- Autoencoder-based anomaly detection (reconstruction error as fraud score)
- Cost-sensitive learning (weight false negatives by transaction amount)
- Real-time scoring pipeline with a streaming framework (Kafka + model server)
- Threshold tuning based on a business-defined cost matrix rather than default 0.5

---
*Built as part of a data science internship project.*
