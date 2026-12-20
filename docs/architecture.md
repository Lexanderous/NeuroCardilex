# Architecture

NeuroCardilex is a modular, single-process ML pipeline. Each stage lives in its own module
and can be used independently.

```mermaid
flowchart TB
    subgraph Ingestion
      A[data.load_raw] --> B[data.clean]
    end
    subgraph Preparation
      B --> C[train_test_split<br/>stratified]
      C --> D[StandardScaler]
      D --> E[smote.smote<br/>train only]
    end
    subgraph Modelling
      E --> F[models.build_models]
      F --> G[fit × 7]
    end
    subgraph Evaluation
      G --> H[evaluation.score]
      G --> I[evaluation.permutation_importances<br/>evaluation.tree_importances]
      H --> J[plots.*]
      I --> J
    end
    subgraph Serving
      G --> K[predict.CardioRiskModel<br/>scaler + model + schema]
      K --> L[(model.joblib)]
      L --> M[cli predict / Python API]
    end
```

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | Single source of truth for the feature schema, validation ranges, risk bands and default paths |
| `data.py` | Load the `;`-separated CSV, convert age to years, remove implausible records |
| `smote.py` | Pure NumPy / scikit-learn SMOTE (no `imbalanced-learn` dependency) |
| `models.py` | Factory returning the seven configured classifiers |
| `evaluation.py` | Metrics, confusion matrices, impurity / permutation / aggregate importance |
| `plots.py` | Headless (`Agg`) figure generation; each function saves and returns a PNG path |
| `pipeline.py` | Orchestrates an experiment and writes metrics, summary, model and figures |
| `predict.py` | `CardioRiskModel` — a self-describing, persistable inference bundle |
| `cli.py` | `neurocardilex train` and `neurocardilex predict` |

## Design decisions

- **No leakage by construction** — the scaler is fitted and SMOTE applied after the split, on
  training data only.
- **Self-describing model artefact** — the saved bundle carries its scaler, feature order and
  test metrics, so inference cannot silently use the wrong column order.
- **Headless plotting** — figures never block, so the pipeline runs in CI and on servers.
- **Deterministic** — every random component is seeded via `--seed`.

## Possible extensions

A FastAPI service wrapping `CardioRiskModel`, a Docker image, and a Streamlit front-end are the
natural next steps (see the roadmap in the README).
