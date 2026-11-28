# Credit-Card Fraud Detection on Highly Imbalanced Data

Detects fraudulent card transactions when only **0.17%** of transactions are fraud, and reports results the way a fraud team would care about them: alerts raised, frauds caught and money recovered.

![Precision-recall curve](reports/pr_curve.png)

## Dataset

[Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 European card transactions over two days, 492 of them fraud. Features `V1`–`V28` are PCA components (anonymised), plus `Time` and `Amount`. `train.py` downloads it automatically (~100 MB).

## What makes this realistic

- **Time-based split, not random.** I train on the earliest 64% of transactions, tune on the next 16% and test on the final 20%. A random split leaks future patterns into training and inflates scores.
- **Precision-recall, not accuracy.** A model that predicts "not fraud" every time is 99.8% accurate and useless. I report PR-AUC and alert-level metrics instead.
- **Threshold chosen on validation data** to hit about 90% precision, so fraud analysts aren't buried in false alarms. The test set is only used once, for the final numbers.
- **Class imbalance** handled with `class_weight="balanced"` (logistic regression) and `scale_pos_weight` (XGBoost) instead of throwing data away.

## Results (final 20% of transactions: 56,962 rows, 75 frauds)

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic regression | 0.986 | 0.742 |
| **XGBoost** | 0.974 | **0.792** |

ROC-AUC looks great for both and barely separates them. PR-AUC, the metric that matters with rare events, shows XGBoost is clearly better.

**At the chosen alert threshold, XGBoost:**

| Metric | Value |
|---|---|
| Alerts raised | 64 (out of 56,962 transactions) |
| Frauds caught | **57 of 75 (76%)** |
| Precision of alerts | 89% |
| Fraud dollars caught | 65.9% |

An analyst would review 64 transactions and find 57 real frauds.

![Feature importance](reports/feature_importance.png)

## Interactive app

```bash
streamlit run app.py
```

Upload a CSV of transactions, adjust the alert threshold, and see flagged transactions, total dollars flagged and (if labels are present) how many alerts are real fraud.

## Run it yourself

```bash
pip install -r requirements.txt
python train.py   # downloads data, trains, writes reports/ and models/
pytest -q
streamlit run app.py
```

## Project structure

```
├── src/
│   ├── data.py    # download, feature engineering, time-based split
│   └── model.py   # logistic regression + XGBoost
├── train.py       # training, threshold selection, metrics, plots
├── app.py         # Streamlit screening app
├── tests/         # pytest checks
└── reports/       # metrics.json, PR curve, feature importance
```

## Tech stack

Python · pandas · scikit-learn · XGBoost · Matplotlib · Streamlit · pytest

---
Built by **Jignesh Vaghela** · [LinkedIn](https://www.linkedin.com/in/jigneshvaghela0205)
