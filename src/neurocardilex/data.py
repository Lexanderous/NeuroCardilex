"""Data loading and physiological-range cleaning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import (
    BMI_LIMITS,
    CATEGORICAL_RANGES,
    DEFAULT_DATA_PATH,
    FEATURES,
    NUMERIC_LIMITS,
    TARGET,
)


@dataclass
class CleaningReport:
    rows_in: int
    rows_out: int

    @property
    def removed(self) -> int:
        return self.rows_in - self.rows_out

    @property
    def removed_pct(self) -> float:
        return 100.0 * self.removed / self.rows_in if self.rows_in else 0.0


def load_raw(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the semicolon-separated Kaggle cardio dataset.

    Drops the ``id`` column and converts ``age`` from days to whole years.
    """
    df = pd.read_csv(path, sep=";")
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    df["age"] = (df["age"] / 365).astype(int)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    return df[FEATURES + [TARGET]]


def add_bmi(df: pd.DataFrame) -> pd.Series:
    return df["weight"] / (df["height"] / 100) ** 2


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Remove missing, duplicated and physiologically implausible rows."""
    rows_in = len(df)
    df = df.dropna().drop_duplicates()

    for col, (lo, hi) in NUMERIC_LIMITS.items():
        df = df[df[col].between(lo, hi)]
    df = df[df["ap_lo"] < df["ap_hi"]]

    for col, (lo, hi) in CATEGORICAL_RANGES.items():
        df = df[df[col].between(lo, hi)]

    bmi = add_bmi(df)
    df = df[bmi.between(*BMI_LIMITS)]

    df = df.reset_index(drop=True)
    return df, CleaningReport(rows_in=rows_in, rows_out=len(df))


def load_clean(path: str | Path = DEFAULT_DATA_PATH) -> tuple[pd.DataFrame, CleaningReport]:
    return clean(load_raw(path))
