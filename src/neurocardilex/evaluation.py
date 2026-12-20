"""Metrics and feature-importance helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def score(y_true, y_pred, y_proba=None) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_proba) if y_proba is not None else float("nan"),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


def tree_importances(models: dict, feature_names: list[str]) -> pd.DataFrame:
    """Impurity-based importances for every model exposing ``feature_importances_``."""
    return pd.DataFrame(
        {
            name: pd.Series(m.feature_importances_, index=feature_names)
            for name, m in models.items()
            if hasattr(m, "feature_importances_")
        }
    )


def permutation_importances(
    model, X, y, feature_names: list[str], n_repeats: int = 15, random_state: int = 42
) -> pd.DataFrame:
    result = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=random_state, scoring="f1", n_jobs=-1
    )
    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_f1_drop": result.importances_mean,
                "std": result.importances_std,
            }
        )
        .sort_values("mean_f1_drop", ascending=False)
        .reset_index(drop=True)
    )


def aggregate_rank(importances: pd.DataFrame) -> pd.Series:
    """Average rank (1 = most important) of each feature across tree models."""
    if importances.empty:
        return pd.Series(dtype=float)
    return importances.rank(ascending=False).mean(axis=1).sort_values()


def confusion(y_true, y_pred) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=[0, 1])
