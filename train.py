"""Train and evaluate fraud detection models on a time-based split.

Usage:  python train.py
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    PrecisionRecallDisplay,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

from src.data import TARGET, add_features, load_data, time_split
from src.model import logistic_model, xgb_model

ROOT = Path(__file__).resolve().parent
REPORTS, MODELS = ROOT / "reports", ROOT / "models"


def recall_at_precision(y, proba, min_precision):
    p, r, t = precision_recall_curve(y, proba)
    ok = p[:-1] >= min_precision
    if not ok.any():
        return 0.0, 1.0
    i = np.argmax(np.where(ok, r[:-1], -1))
    return float(r[i]), float(t[i])


def main():
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    raw = load_data()
    train_all, test = time_split(raw)
    # Hold out the latest slice of training data to pick the alert threshold
    train, val = time_split(train_all, test_frac=0.2)
    train, val, test = add_features(train), add_features(val), add_features(test)
    X_tr, y_tr = train.drop(columns=[TARGET]), train[TARGET]
    X_va, y_va = val.drop(columns=[TARGET]), val[TARGET]
    X_te, y_te = test.drop(columns=[TARGET]), test[TARGET]
    print(
        f"Train: {len(X_tr):,} ({y_tr.sum()} frauds) | Validation: {len(X_va):,} ({y_va.sum()} frauds) "
        f"| Test: {len(X_te):,} ({y_te.sum()} frauds)"
    )

    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    models = {"logistic_regression": logistic_model(), "xgboost": xgb_model(spw)}

    results, probas = {}, {}
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        proba = m.predict_proba(X_te)[:, 1]
        probas[name] = proba
        results[name] = {
            "roc_auc": round(roc_auc_score(y_te, proba), 4),
            "pr_auc": round(average_precision_score(y_te, proba), 4),
        }
        PrecisionRecallDisplay.from_predictions(y_te, proba, name=name.replace("_", " ").title(), ax=ax)
    ax.set_title("Precision-recall on later (unseen) transactions")
    fig.tight_layout()
    fig.savefig(REPORTS / "pr_curve.png", dpi=120)

    # Business view: choose the threshold that gives 90% precision on the
    # validation slice, then measure alerts and money caught on the test set
    _, thr = recall_at_precision(y_va, models["xgboost"].predict_proba(X_va)[:, 1], 0.90)
    proba = probas["xgboost"]
    flagged = proba >= thr
    fraud_amt = test.loc[y_te == 1, "Amount"].sum()
    caught_amt = test.loc[(y_te == 1) & flagged, "Amount"].sum()
    results["xgboost"].update(
        {
            "threshold": round(thr, 4),
            "alerts_raised": int(flagged.sum()),
            "frauds_caught": int((flagged & (y_te == 1)).sum()),
            "frauds_total": int(y_te.sum()),
            "precision_on_test": round(float((flagged & (y_te == 1)).sum() / max(flagged.sum(), 1)), 3),
            "fraud_amount_caught_pct": round(100 * caught_amt / fraud_amt, 1),
        }
    )

    # Feature importance
    imp = (
        dict(zip(X_tr.columns, models["xgboost"].feature_importances_))
    )
    top = sorted(imp.items(), key=lambda kv: kv[1], reverse=True)[:12]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.barh([k for k, _ in top][::-1], [v for _, v in top][::-1], color="#3b6fb6")
    ax.set_title("XGBoost feature importance (gain)")
    fig.tight_layout()
    fig.savefig(REPORTS / "feature_importance.png", dpi=120)

    print(json.dumps(results, indent=2))
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))
    joblib.dump({"model": models["xgboost"], "threshold": thr, "columns": list(X_tr.columns)}, MODELS / "fraud_model.joblib")


if __name__ == "__main__":
    main()
