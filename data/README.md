# Dataset

`cardio_train.csv` — the public **Cardiovascular Disease dataset** (70,000 patient records)
by Svetlana Ulianova, distributed via
[Kaggle](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset).
It is included here unmodified for reproducibility; all rights remain with the original author.

| Column | Type | Description | Encoding |
|---|---|---|---|
| `id` | int | Record identifier (dropped) | — |
| `age` | int | Age **in days** (converted to years by the pipeline) | — |
| `gender` | cat | Sex | 1 = female, 2 = male |
| `height` | int | Height (cm) | — |
| `weight` | float | Weight (kg) | — |
| `ap_hi` | int | Systolic blood pressure (mmHg) | — |
| `ap_lo` | int | Diastolic blood pressure (mmHg) | — |
| `cholesterol` | cat | Cholesterol | 1 normal, 2 above normal, 3 well above normal |
| `gluc` | cat | Glucose | 1 normal, 2 above normal, 3 well above normal |
| `smoke` | bin | Smoker | 0 / 1 |
| `alco` | bin | Alcohol intake | 0 / 1 |
| `active` | bin | Physically active | 0 / 1 |
| `cardio` | bin | **Target** — presence of cardiovascular disease | 0 / 1 |

File format: `;`-separated, header row, no missing values (but many implausible blood-pressure
and anthropometric entries, which the cleaning step removes — see `docs/methodology.md`).
