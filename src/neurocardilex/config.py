"""Central configuration: feature schema, physiological limits and defaults."""

from __future__ import annotations

from pathlib import Path

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.25
SMOTE_K: int = 5

TARGET: str = "cardio"

FEATURES: list[str] = [
    "age",          # years (converted from days)
    "gender",       # 1 = female, 2 = male
    "height",       # cm
    "weight",       # kg
    "ap_hi",        # systolic blood pressure, mmHg
    "ap_lo",        # diastolic blood pressure, mmHg
    "cholesterol",  # 1 = normal, 2 = above normal, 3 = well above normal
    "gluc",         # 1 = normal, 2 = above normal, 3 = well above normal
    "smoke",        # 0 / 1
    "alco",         # 0 / 1
    "active",       # 0 / 1 (physically active)
]

# Inclusive physiological ranges used to drop implausible records.
NUMERIC_LIMITS: dict[str, tuple[float, float]] = {
    "ap_hi": (60, 250),
    "ap_lo": (40, 200),
    "height": (100, 220),
    "weight": (30, 200),
    "age": (18, 100),
}

CATEGORICAL_RANGES: dict[str, tuple[int, int]] = {
    "gender": (1, 2),
    "cholesterol": (1, 3),
    "gluc": (1, 3),
    "smoke": (0, 1),
    "alco": (0, 1),
    "active": (0, 1),
    "cardio": (0, 1),
}

BMI_LIMITS: tuple[float, float] = (10, 80)

# Probability thresholds (lower bound, label) checked from highest to lowest.
RISK_BANDS: list[tuple[float, str]] = [
    (0.75, "HIGH"),
    (0.50, "MODERATE-HIGH"),
    (0.35, "MODERATE"),
    (0.00, "LOW"),
]

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH: Path = PROJECT_ROOT / "data" / "cardio_train.csv"
DEFAULT_OUTPUT_DIR: Path = PROJECT_ROOT / "reports"
