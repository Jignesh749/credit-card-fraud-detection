"""Streamlit app: upload transactions and get fraud alerts.

Run:  streamlit run app.py   (train first with: python train.py)
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.data import TARGET, add_features

MODEL_PATH = Path(__file__).resolve().parent / "models" / "fraud_model.joblib"

st.set_page_config(page_title="Fraud Alert Screener", page_icon="🛡️")
st.title("Credit-Card Fraud Screener")
st.caption("XGBoost model trained on 182k historical transactions. Upload a CSV in the Kaggle creditcard.csv format.")

if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train.py` first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model, cols = bundle["model"], bundle["columns"]
threshold = st.slider("Alert threshold", 0.05, 0.99, float(round(bundle["threshold"], 2)), 0.01)

uploaded = st.file_uploader("Transactions CSV", type="csv")
if uploaded is None:
    st.info("Upload a file to score it. Tip: use a sample of data/creditcard.csv.")
    st.stop()

raw = pd.read_csv(uploaded)
X = add_features(raw.drop(columns=[TARGET], errors="ignore"))[cols]
raw["fraud_probability"] = model.predict_proba(X)[:, 1]
alerts = raw[raw["fraud_probability"] >= threshold].sort_values("fraud_probability", ascending=False)

c1, c2, c3 = st.columns(3)
c1.metric("Transactions", f"{len(raw):,}")
c2.metric("Alerts", f"{len(alerts):,}")
c3.metric("Amount flagged", f"${alerts['Amount'].sum():,.2f}")

if TARGET in raw:
    hit = int(alerts[TARGET].sum())
    st.write(f"Of these alerts, **{hit}** are confirmed fraud (out of {int(raw[TARGET].sum())} in the file).")

st.dataframe(alerts[["Time", "Amount", "fraud_probability"] + ([TARGET] if TARGET in raw else [])].head(200))
