"""End-to-end experiment: clean -> split -> scale -> SMOTE -> train -> evaluate -> explain."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from . import evaluation, plots
from .config import (
    DEFAULT_DATA_PATH,
    DEFAULT_OUTPUT_DIR,
    FEATURES,
    RANDOM_STATE,
    SMOTE_K,
    TARGET,
    TEST_SIZE,
)
from .data import load_clean
from .models import build_models
from .predict import CardioRiskModel
from .smote import smote

log = logging.getLogger(__name__)


@dataclass
class RunResult:
    metrics: pd.DataFrame
    best_model_name: str
    bundle: CardioRiskModel
    artifacts: dict[str, Path] = field(default_factory=dict)


def run(
    data_path: str | Path = DEFAULT_DATA_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    models: list[str] | None = None,
    sample: int | None = None,
    make_plots: bool = True,
) -> RunResult:
    """Run the full NeuroCardilex experiment and write all artifacts to ``output_dir``."""
    out = Path(output_dir)
    fig_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    # 1. Data
    df, report = load_clean(data_path)
    if sample and sample < len(df):
        df = df.sample(sample, random_state=random_state).reset_index(drop=True)
    log.info("Rows: %d -> %d after cleaning (%.2f%% removed)",
             report.rows_in, report.rows_out, report.removed_pct)

    if make_plots:
        artifacts["eda"] = plots.eda_dashboard(df, fig_dir / "eda_dashboard.png")
        artifacts["corr"] = plots.correlation_heatmap(df, fig_dir / "correlation_heatmap.png")

    # 2. Split -> scale -> SMOTE (train only, so the test set stays untouched)
    X, y = df[FEATURES], df[TARGET].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
    X_bal, y_bal = smote(X_tr_s, y_tr, k=SMOTE_K, random_state=random_state)
    log.info("Train %d -> %d after SMOTE | test %d", len(y_tr), len(y_bal), len(y_te))

    # 3. Train & evaluate
    zoo = build_models(random_state)
    if models:
        unknown = set(models) - set(zoo)
        if unknown:
            raise ValueError(f"Unknown models {sorted(unknown)}; choose from {list(zoo)}")
        zoo = {k: v for k, v in zoo.items() if k in models}

    rows, preds, probas, fitted = {}, {}, {}, {}
    for name, model in zoo.items():
        t0 = time.perf_counter()
        model.fit(X_bal, y_bal)
        proba = model.predict_proba(X_te_s)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows[name] = {**evaluation.score(y_te, pred, proba),
                      "Train time (s)": time.perf_counter() - t0}
        preds[name], probas[name], fitted[name] = pred, proba, model
        log.info("%-22s F1=%.4f AUC=%.4f", name, rows[name]["F1"], rows[name]["ROC-AUC"])

    metrics = pd.DataFrame(rows).T.sort_values("F1", ascending=False)
    metrics.index.name = "model"
    best = metrics.index[0]
    cm_best = evaluation.confusion(y_te, preds[best])

    # 4. Persist metrics & model
    metrics.round(4).to_csv(out / "metrics.csv")
    artifacts["metrics"] = out / "metrics.csv"
    bundle = CardioRiskModel(fitted[best], scaler, FEATURES, name=best,
                             metrics={k: float(v) for k, v in metrics.loc[best].items()})
    artifacts["model"] = bundle.save(out / "model.joblib")

    # 5. Explainability
    tree_imp = evaluation.tree_importances(fitted, FEATURES)
    perm = evaluation.permutation_importances(fitted[best], X_te_s, y_te, FEATURES,
                                              random_state=random_state)
    perm.round(5).to_csv(out / "permutation_importance.csv", index=False)
    rank = evaluation.aggregate_rank(tree_imp)

    summary = {
        "dataset": {"rows_raw": report.rows_in, "rows_clean": report.rows_out,
                    "rows_used": len(df), "train": int(len(y_tr)),
                    "train_after_smote": int(len(y_bal)), "test": int(len(y_te)),
                    "test_size": test_size, "random_state": random_state},
        "best_model": best,
        "best_metrics": bundle.metrics,
        "confusion_matrix": {"tn": int(cm_best[0, 0]), "fp": int(cm_best[0, 1]),
                             "fn": int(cm_best[1, 0]), "tp": int(cm_best[1, 1])},
        "top_features_permutation": perm["feature"].head(5).tolist(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    artifacts["summary"] = out / "summary.json"

    # 6. Figures
    if make_plots:
        artifacts["metrics_fig"] = plots.metric_comparison(metrics, fig_dir / "model_comparison.png")
        artifacts["roc"] = plots.roc_curves(y_te, probas, metrics["ROC-AUC"].to_dict(),
                                            fig_dir / "roc_curves.png")
        artifacts["cm_best"] = plots.confusion_best(cm_best, best, fig_dir / "confusion_best.png")
        artifacts["cm_all"] = plots.confusion_grid(
            {n: evaluation.confusion(y_te, p) for n, p in preds.items()},
            metrics["F1"].to_dict(), fig_dir / "confusion_all_models.png")
        if not tree_imp.empty:
            artifacts["fi_tree"] = plots.tree_importance(tree_imp, fig_dir / "importance_tree.png")
            artifacts["fi_rank"] = plots.aggregate_rank_plot(rank, fig_dir / "importance_rank.png")
        artifacts["fi_perm"] = plots.permutation_importance_plot(
            perm, best, fig_dir / "importance_permutation.png")

    return RunResult(metrics=metrics, best_model_name=best, bundle=bundle, artifacts=artifacts)


