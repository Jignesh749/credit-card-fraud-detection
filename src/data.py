"""Load the Kaggle credit-card fraud dataset (284,807 transactions, 492 frauds)."""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

DATA_URL = (
    "https://raw.githubusercontent.com/nsethi31/"
    "Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"
)
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "creditcard.csv"
TARGET = "Class"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading dataset (~100 MB)...")
        urlretrieve(DATA_URL, path)
    return pd.read_csv(path)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add simple engineered features on top of the PCA components."""
    out = df.copy()
    out["hour"] = (out["Time"] // 3600) % 24
    out["log_amount"] = (out["Amount"] + 1).apply(__import__("math").log)
    return out.drop(columns=["Time"])


def time_split(df: pd.DataFrame, test_frac: float = 0.2):
    """Train on earlier transactions, test on later ones, like production."""
    df = df.sort_values("Time")
    cut = int(len(df) * (1 - test_frac))
    return df.iloc[:cut], df.iloc[cut:]
