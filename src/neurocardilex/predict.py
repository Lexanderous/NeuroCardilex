"""Single-patient inference on a saved model bundle."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .config import FEATURES, RISK_BANDS


def risk_level(probability: float) -> str:
    """Map a disease probability to a coarse risk band."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be in [0, 1], got {probability}")
    for threshold, label in RISK_BANDS:
        if probability >= threshold:
            return label
    return RISK_BANDS[-1][1]


@dataclass
class Prediction:
    prediction: int
    probability: float
    risk_level: str

    def as_dict(self) -> dict[str, Any]:
        return {"prediction": self.prediction, "probability": round(self.probability, 4),
                "risk_level": self.risk_level}


class CardioRiskModel:
    """A fitted scaler + classifier pair with the feature order it expects."""

    def __init__(self, model, scaler, features: list[str] | None = None,
                 name: str = "model", metrics: dict | None = None):
        self.model = model
        self.scaler = scaler
        self.features = list(features or FEATURES)
        self.name = name
        self.metrics = metrics or {}

    def _frame(self, patients: pd.DataFrame | Mapping[str, Any]) -> pd.DataFrame:
        df = pd.DataFrame([patients]) if isinstance(patients, Mapping) else patients
        missing = set(self.features) - set(df.columns)
        if missing:
            raise ValueError(f"Missing patient fields: {sorted(missing)}")
        return df[self.features]

    def predict_proba(self, patients) -> pd.Series:
        X = self.scaler.transform(self._frame(patients))
        return pd.Series(self.model.predict_proba(X)[:, 1])

    def predict(self, patient: Mapping[str, Any]) -> Prediction:
        p = float(self.predict_proba(patient).iloc[0])
        return Prediction(prediction=int(p >= 0.5), probability=p, risk_level=risk_level(p))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> CardioRiskModel:
        obj = joblib.load(path)
        if not isinstance(obj, CardioRiskModel):
            raise TypeError(f"{path} does not contain a CardioRiskModel")
        return obj
