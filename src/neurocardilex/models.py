"""Model zoo: one linear baseline, bagging, boosting and a stacking ensemble."""

from __future__ import annotations

from sklearn.base import ClassifierMixin
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression

from .config import RANDOM_STATE


def build_models(random_state: int = RANDOM_STATE, n_jobs: int | None = -1) -> dict[str, ClassifierMixin]:
    """Return the seven classifiers benchmarked in the paper, keyed by display name."""
    rs = random_state
    base_estimators = [
        ("rf", RandomForestClassifier(n_estimators=100, max_depth=12, random_state=rs, n_jobs=n_jobs)),
        ("hgb", HistGradientBoostingClassifier(max_iter=200, random_state=rs)),
        ("et", ExtraTreesClassifier(n_estimators=100, max_depth=12, random_state=rs, n_jobs=n_jobs)),
    ]
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=0.5, random_state=rs),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=15, random_state=rs, n_jobs=n_jobs
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200, max_depth=15, random_state=rs, n_jobs=n_jobs
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=6, random_state=rs
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, max_depth=5, random_state=rs
        ),
        "AdaBoost": AdaBoostClassifier(n_estimators=150, learning_rate=0.5, random_state=rs),
        "Stacking Ensemble": StackingClassifier(
            estimators=base_estimators,
            final_estimator=LogisticRegression(max_iter=500, C=1.0),
            cv=5,
            n_jobs=n_jobs,
        ),
    }
