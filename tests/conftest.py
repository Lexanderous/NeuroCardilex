import numpy as np
import pandas as pd
import pytest

from neurocardilex.config import FEATURES


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """Small, valid, learnable dataset in the cleaned schema (age already in years)."""
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({
        "age": rng.integers(30, 70, n),
        "gender": rng.integers(1, 3, n),
        "height": rng.integers(150, 195, n),
        "weight": rng.integers(50, 110, n).astype(float),
        "ap_hi": rng.integers(100, 180, n),
        "cholesterol": rng.integers(1, 4, n),
        "gluc": rng.integers(1, 4, n),
        "smoke": rng.integers(0, 2, n),
        "alco": rng.integers(0, 2, n),
        "active": rng.integers(0, 2, n),
    })
    df["ap_lo"] = df["ap_hi"] - rng.integers(30, 50, n)
    risk = (df["ap_hi"] - 140) / 20 + (df["age"] - 50) / 10 + (df["cholesterol"] - 2)
    df["cardio"] = (risk + rng.normal(0, 0.5, n) > 0).astype(int)
    return df[FEATURES + ["cardio"]]


@pytest.fixture
def raw_csv(tmp_path, synthetic_df):
    """Write the fixture in the raw Kaggle format (id column, age in days, ';' separator)."""
    raw = synthetic_df.copy()
    raw["age"] = raw["age"] * 365 + 10
    raw.insert(0, "id", range(len(raw)))
    path = tmp_path / "cardio.csv"
    raw.to_csv(path, sep=";", index=False)
    return path
