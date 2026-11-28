import numpy as np
import pandas as pd

from src.data import add_features, time_split
from src.model import xgb_model


def _fake(n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = np.arange(n) * 60
    df["Amount"] = rng.exponential(80, n)
    df["Class"] = (rng.random(n) < 0.05).astype(int)
    df.loc[df.Class == 1, "V14"] -= 4  # make fraud learnable
    return df


def test_time_split_is_chronological():
    train, test = time_split(_fake())
    assert train["Time"].max() <= test["Time"].min()


def test_features_added():
    out = add_features(_fake())
    assert {"hour", "log_amount"} <= set(out.columns)
    assert "Time" not in out


def test_model_learns_signal():
    df = add_features(_fake(2000))
    X, y = df.drop(columns=["Class"]), df["Class"]
    m = xgb_model(scale_pos_weight=19).fit(X[:1500], y[:1500])
    proba = m.predict_proba(X[1500:])[:, 1]
    assert proba[y[1500:] == 1].mean() > proba[y[1500:] == 0].mean()
