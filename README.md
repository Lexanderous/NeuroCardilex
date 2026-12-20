<div align="center">

# 🫀 NeuroCardilex

### A Machine Learning Framework for Cardiovascular Disease Prediction

*Physiological data cleaning · SMOTE class balancing · 7-model benchmark · Stacking ensemble · Explainable feature analysis*

[![CI](https://github.com/Lexanderous/NeuroCardilex/actions/workflows/ci.yml/badge.svg)](https://github.com/Lexanderous/NeuroCardilex/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)](https://github.com/astral-sh/ruff)
[![Paper](https://img.shields.io/badge/Paper-IEEE%20NMIC%202026-00629B?logo=ieee&logoColor=white)](#-publication)

</div>

---

## 📌 Overview

Cardiovascular diseases (CVDs) are the leading cause of death worldwide. **NeuroCardilex** is a
reproducible, end-to-end machine-learning pipeline that predicts the presence of cardiovascular
disease from 11 routinely collected clinical, demographic and lifestyle attributes.

Trained and evaluated on **70,000 patient records** (65,425 after cleaning), the framework
benchmarks seven classifiers and selects a **Stacking Ensemble** that reaches
**F1 = 0.722** and **ROC-AUC = 0.796** on a held-out test set — while surfacing *why* it predicts
what it does via tree-based and permutation feature importance.

> The accompanying research paper was **accepted for presentation and publication at IEEE NMIC-2026**
> (indexed in IEEE Xplore / Scopus).

### ✨ Highlights

| | |
|---|---|
| 🧹 **Clinically-informed cleaning** | Removes physiologically impossible records (e.g. BP 16020/80, diastolic ≥ systolic, BMI < 10) — 6.5 % of the raw data |
| ⚖️ **Leak-free SMOTE** | Dependency-free SMOTE implementation applied *only* to the training split, after scaling |
| 🤖 **7-model benchmark** | Logistic Regression, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, AdaBoost, Stacking |
| 🩺 **Medically relevant metrics** | Ranks by F1; reports Recall (sensitivity), Specificity, ROC-AUC and MCC — not just accuracy |
| 🔍 **Explainability** | Three layers: impurity importance, permutation importance (ΔF1) and cross-model aggregate rank |
| 📦 **Production-ready packaging** | `pip install`-able package, CLI, saved model bundle, tests and CI on 3 OSes |

---

## 📊 Results

Test set: 16,357 patients (25 % stratified hold-out, `random_state=42`). Models ranked by F1.

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | MCC |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 🏆 **Stacking Ensemble** | 0.7286 | 0.7502 | **0.6966** | 0.7616 | **0.7224** | 0.7958 | 0.4589 |
| Gradient Boosting | 0.7282 | 0.7514 | 0.6932 | 0.7642 | 0.7211 | **0.7960** | 0.4583 |
| Extra Trees | 0.7274 | 0.7507 | 0.6921 | 0.7637 | 0.7202 | 0.7927 | 0.4567 |
| HistGradientBoosting | **0.7287** | 0.7552 | 0.6877 | 0.7709 | 0.7199 | 0.7955 | **0.4598** |
| Random Forest | 0.7246 | 0.7482 | 0.6884 | 0.7618 | 0.7170 | 0.7919 | 0.4512 |
| Logistic Regression | 0.7210 | 0.7479 | 0.6784 | 0.7649 | 0.7114 | 0.7875 | 0.4447 |
| AdaBoost | 0.7199 | **0.7586** | 0.6563 | **0.7852** | 0.7037 | 0.7884 | 0.4449 |

**Best model confusion matrix (Stacking Ensemble):** TP = 5,776 · TN = 6,142 · FP = 1,923 · FN = 2,516

<p align="center">
  <img src="docs/images/model_comparison.png" width="62%" alt="Multi-metric comparison"/>
  <img src="docs/images/roc_curves.png" width="36%" alt="ROC curves"/>
</p>

### 🔍 What drives the prediction?

Permutation importance on the Stacking Ensemble (mean drop in F1 when a feature is shuffled):

| Rank | Feature | ΔF1 | Clinical interpretation |
|:---:|---|:---:|---|
| 1 | `ap_hi` — systolic BP | **0.124** | Hypertension directly strains the heart muscle — by far the dominant signal |
| 2 | `cholesterol` | 0.028 | Elevated LDL drives arterial plaque formation |
| 3 | `age` | 0.022 | Cardiovascular risk rises steeply after 40 |
| 4 | `ap_lo` — diastolic BP | 0.005 | Persistent arterial pressure promotes atherosclerosis |
| 5 | `weight` | 0.002 | Obesity is linked to hypertension and dyslipidaemia |

<p align="center">
  <img src="docs/images/importance_permutation.png" width="49%" alt="Permutation importance"/>
  <img src="docs/images/confusion_best.png" width="45%" alt="Confusion matrix"/>
</p>

<details>
<summary><b>More figures</b> — EDA dashboard, correlations, all confusion matrices, tree importances</summary>

<br/>

![EDA dashboard](docs/images/eda_dashboard.png)
![Correlation heatmap](docs/images/correlation_heatmap.png)
![All confusion matrices](docs/images/confusion_all_models.png)
![Tree-based importance](docs/images/importance_tree.png)
![Aggregate importance rank](docs/images/importance_rank.png)

</details>

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[(cardio_train.csv<br/>70,000 records)] --> B[Load & convert<br/>age → years]
    B --> C[Physiological cleaning<br/>BP · height · weight · BMI · codes]
    C -->|65,425 rows| D[Stratified split<br/>75 / 25]
    D -->|train| E[StandardScaler<br/>fit on train]
    D -->|test| T[Scale with<br/>train statistics]
    E --> F[SMOTE<br/>train only]
    F --> G{{7 classifiers}}
    G --> H[Evaluate on test<br/>Acc · P · R · Spec · F1 · AUC · MCC]
    T --> H
    H --> I[Select best by F1]
    I --> J[Explainability<br/>impurity · permutation · rank]
    I --> K[(model.joblib<br/>scaler + model + schema)]
    K --> L[CLI / Python API<br/>risk prediction]
```

See [`docs/architecture.md`](docs/architecture.md) and [`docs/methodology.md`](docs/methodology.md) for details.

---

## 🚀 Quick start

```bash
git clone https://github.com/Lexanderous/NeuroCardilex.git
cd NeuroCardilex
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .
```

### Train the full benchmark (~1–2 min on a laptop)

```bash
neurocardilex -v train
```

Writes to `reports/`:

```
reports/
├── metrics.csv                  # all models × all metrics
├── summary.json                 # dataset sizes, best model, confusion matrix
├── permutation_importance.csv
├── model.joblib                 # best model + scaler + feature schema
└── figures/                     # 9 publication-quality PNGs
```

Useful options: `--models "Random Forest" "Stacking Ensemble"`, `--sample 5000`, `--test-size 0.2`,
`--seed 7`, `--no-plots`. Run `neurocardilex train -h` for all of them.

### Predict for a single patient

```bash
neurocardilex predict --age 55 --gender 2 --height 170 --weight 90 \
    --ap-hi 180 --ap-lo 110 --cholesterol 3 --gluc 2 --smoke --alco
```

```json
{
  "model": "Stacking Ensemble",
  "prediction": 1,
  "probability": 0.8784,
  "risk_level": "HIGH"
}
```

Risk bands: **LOW** < 0.35 ≤ **MODERATE** < 0.50 ≤ **MODERATE-HIGH** < 0.75 ≤ **HIGH**.

### Python API

```python
from neurocardilex import CardioRiskModel
from neurocardilex.pipeline import run

result = run()                      # full benchmark → metrics table + best model bundle
print(result.metrics[["F1", "ROC-AUC"]])

model = CardioRiskModel.load("reports/model.joblib")
print(model.predict({
    "age": 48, "gender": 1, "height": 162, "weight": 70, "ap_hi": 130, "ap_lo": 85,
    "cholesterol": 2, "gluc": 1, "smoke": 0, "alco": 0, "active": 1,
}).as_dict())
```

---

## 📁 Repository structure

```
NeuroCardilex/
├── src/neurocardilex/
│   ├── config.py        # feature schema, physiological limits, risk bands
│   ├── data.py          # loading + cleaning
│   ├── smote.py         # dependency-free SMOTE
│   ├── models.py        # the 7 classifiers
│   ├── evaluation.py    # metrics + feature importance
│   ├── plots.py         # figures (headless)
│   ├── pipeline.py      # end-to-end experiment
│   ├── predict.py       # CardioRiskModel bundle + risk banding
│   └── cli.py           # `neurocardilex train | predict`
├── tests/               # pytest suite (data, SMOTE, prediction, end-to-end)
├── data/                # Kaggle cardiovascular dataset + data dictionary
├── docs/                # methodology, architecture, figures
├── .github/             # CI workflow, issue & PR templates
├── pyproject.toml
└── CITATION.cff
```

---

## 🧪 Development

```bash
pip install -e ".[dev]"
ruff check .
pytest --cov=neurocardilex
```

CI runs lint, the test suite on Ubuntu / Windows / macOS × Python 3.10 / 3.12, and a smoke
training run on the real dataset for every push and pull request. See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## 🗺️ Roadmap

- [ ] Hyperparameter search (Optuna / Bayesian optimisation) with nested cross-validation
- [ ] SHAP explanations for per-patient reasoning
- [ ] Probability calibration and decision-threshold tuning for higher sensitivity
- [ ] XGBoost / LightGBM / CatBoost base learners
- [ ] REST API (FastAPI) and Docker image for deployment
- [ ] Interactive Streamlit dashboard for clinicians

---

## 📄 Publication

> A. Agalya, D. Bhattacharya, and V. S. Jakhar,
> **"NeuroCardilex: A Machine Learning Framework for Cardiovascular Disease Prediction,"**
> accepted at the *IEEE International Conference NMIC-2026*.

If this work is useful to you, please cite it — GitHub's **"Cite this repository"** button uses
[`CITATION.cff`](CITATION.cff).

```bibtex
@inproceedings{agalya2026neurocardilex,
  title     = {NeuroCardilex: A Machine Learning Framework for Cardiovascular Disease Prediction},
  author    = {Agalya, A. and Bhattacharya, Debabrata and Jakhar, Vishal Singh},
  booktitle = {IEEE NMIC 2026},
  year      = {2026},
  note      = {Accepted}
}
```

---

## 👥 Authors

| | Role |
|---|---|
| **Debabrata Bhattacharya** | ML pipeline, experimentation, paper |
| **Vishal Singh Jakhar** | Data analysis, evaluation, paper |
| **Mrs. A. Agalya** | Faculty mentor |

Department of Computing Technologies, **SRM Institute of Science and Technology**, Chennai, India.

---

## ⚠️ Disclaimer

NeuroCardilex is a **research and educational project**. It is **not** a medical device and must not
be used for diagnosis or treatment decisions. Always consult a qualified healthcare professional.

## 📜 License

Code is released under the [MIT License](LICENSE). The dataset is the public
[Kaggle Cardiovascular Disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)
by Svetlana Ulianova — see [`data/README.md`](data/README.md).
