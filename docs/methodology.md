# Methodology

This document describes exactly what the code in `src/neurocardilex/` does, step by step.

## 1. Data

The public Kaggle *Cardiovascular Disease* dataset: 70,000 records, 11 features, binary target
`cardio`. See [`data/README.md`](../data/README.md) for the full data dictionary.

## 2. Cleaning (`data.py`)

The raw data contains many entries that are physiologically impossible (e.g. systolic BP of
16020, negative diastolic BP, heights of 55 cm). These are removed rather than imputed:

| Rule | Range kept |
|---|---|
| Systolic BP `ap_hi` | 60 – 250 mmHg |
| Diastolic BP `ap_lo` | 40 – 200 mmHg, and `ap_lo < ap_hi` |
| Height | 100 – 220 cm |
| Weight | 30 – 200 kg |
| Age | 18 – 100 years (converted from days) |
| BMI (derived) | 10 – 80 kg/m² |
| Categorical codes | must match the documented encoding |

Duplicates and missing rows are dropped. **Result: 70,000 → 65,425 rows (6.54 % removed).**
The cleaned classes are close to balanced (32,259 negative / 33,166 positive).

## 3. Split, scaling and SMOTE (`pipeline.py`, `smote.py`)

1. **Stratified 75 / 25 train–test split** (`random_state = 42`) → 49,068 train / 16,357 test.
2. **StandardScaler** fitted on the training split only, then applied to both splits.
3. **SMOTE** (k = 5) applied to the scaled **training split only**, so no synthetic or test
   information leaks into evaluation. Each synthetic point is
   `x + u · (x_nn − x)`, `u ~ U(0, 1)`, where `x_nn` is one of the k nearest minority neighbours.

Because the cleaned data is already nearly balanced, SMOTE adds only ~680 samples here; it is kept
so the pipeline remains correct on more imbalanced cohorts.

## 4. Models (`models.py`)

| Family | Model | Key hyperparameters |
|---|---|---|
| Linear | Logistic Regression | C = 0.5 |
| Bagging | Random Forest | 200 trees, max_depth 15 |
| Bagging | Extra Trees | 200 trees, max_depth 15 |
| Boosting | Gradient Boosting | 150 trees, lr 0.1, depth 5 |
| Boosting | HistGradientBoosting | 300 iters, lr 0.05, depth 6 |
| Boosting | AdaBoost | 150 estimators, lr 0.5 |
| Stacking | RF + HGB + ET → Logistic Regression | 5-fold out-of-fold meta-features |

## 5. Evaluation (`evaluation.py`)

All metrics are computed on the untouched test set at a 0.5 threshold: Accuracy, Precision,
Recall (sensitivity), Specificity, F1, ROC-AUC and Matthews correlation coefficient. Models are
ranked by **F1** because, in screening, both missed cases (FN) and false alarms (FP) are costly,
and accuracy alone hides that trade-off.

## 6. Explainability

1. **Impurity-based importance** for every tree model.
2. **Permutation importance** on the best model — the mean drop in F1 over 15 shuffles per feature.
3. **Aggregate rank** — each feature's average importance rank across all tree models.

All three agree that **systolic blood pressure** is the dominant predictor, followed by
cholesterol and age.

## 7. Limitations

- The dataset is a single cross-sectional cohort; external validation has not been performed.
- Several features are coarse (3-level cholesterol / glucose, self-reported lifestyle).
- Hyperparameters were selected manually, not by nested cross-validation.
- The ~0.80 AUC ceiling seen across all model families suggests the limit is the information in
  the features rather than model capacity.
