"""NeuroCardilex — a machine learning framework for cardiovascular disease prediction."""

from .predict import CardioRiskModel, Prediction, risk_level
from .smote import smote

__version__ = "1.0.0"
__all__ = ["CardioRiskModel", "Prediction", "risk_level", "smote", "__version__"]
