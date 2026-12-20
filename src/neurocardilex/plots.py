"""Publication-quality figures. Every function saves a PNG and returns its path."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: safe for CI and servers

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from .data import add_bmi  # noqa: E402

NEG, POS = "#4ECDC4", "#FF6B6B"
LABELS = ["No Disease", "Disease"]
DPI = 200


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _hist_by_class(ax, df, col, bins=25):
    for val, lbl, c in zip([0, 1], LABELS, [NEG, POS]):
        ax.hist(df.loc[df["cardio"] == val, col], bins=bins, alpha=0.6, label=lbl,
                color=c, edgecolor="black", linewidth=0.4)
    ax.legend(fontsize=8)


def eda_dashboard(df: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    fig.subplots_adjust(hspace=0.45, wspace=0.3)
    ax = axes.ravel()

    vc = df["cardio"].value_counts().sort_index()
    bars = ax[0].bar(LABELS, vc.values, color=[NEG, POS], edgecolor="black")
    for b, v in zip(bars, vc.values):
        ax[0].text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom",
                   fontweight="bold")
    ax[0].set_title("Class Distribution", fontweight="bold")

    for a, col, title in [(ax[1], "age", "Age (years)"), (ax[2], "ap_hi", "Systolic BP (mmHg)"),
                          (ax[3], "ap_lo", "Diastolic BP (mmHg)")]:
        _hist_by_class(a, df, col)
        a.set_title(f"{title} by Class", fontweight="bold")

    for a, col, title in [(ax[4], "cholesterol", "Cholesterol"), (ax[5], "gluc", "Glucose")]:
        ct = pd.crosstab(df[col], df["cardio"], normalize="index") * 100
        ct.plot(kind="bar", ax=a, color=[NEG, POS], edgecolor="black", rot=0)
        a.set_title(f"{title} Level vs Disease %", fontweight="bold")
        a.set_xlabel("1 = normal, 2 = above, 3 = well above")
        a.legend(LABELS, fontsize=8)

    viz = df.assign(bmi=add_bmi(df))
    _hist_by_class(ax[6], viz, "bmi")
    ax[6].set_title("BMI (kg/m²) by Class", fontweight="bold")

    factors = ["smoke", "alco", "active"]
    x, w = np.arange(3), 0.35
    ax[7].bar(x - w / 2, [df.loc[df.cardio == 0, f].mean() * 100 for f in factors], w,
              color=NEG, edgecolor="black", label=LABELS[0])
    ax[7].bar(x + w / 2, [df.loc[df.cardio == 1, f].mean() * 100 for f in factors], w,
              color=POS, edgecolor="black", label=LABELS[1])
    ax[7].set_xticks(x, ["Smoking", "Alcohol", "Active"])
    ax[7].set_title("Lifestyle Factors (% positive)", fontweight="bold")
    ax[7].legend(fontsize=8)

    bp = ax[8].boxplot([df.loc[df.cardio == 0, "weight"], df.loc[df.cardio == 1, "weight"]],
                       patch_artist=True, widths=0.5, medianprops={"color": "black"})
    for p, c in zip(bp["boxes"], [NEG, POS]):
        p.set_facecolor(c)
    ax[8].set_xticks([1, 2], LABELS)
    ax[8].set_title("Weight (kg) by Class", fontweight="bold")

    fig.suptitle("Cardiovascular Disease — EDA Dashboard", fontsize=16, fontweight="bold", y=0.93)
    return _save(fig, out)


def correlation_heatmap(df: pd.DataFrame, out: Path) -> Path:
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True,
                linewidths=0.6, mask=np.triu(np.ones_like(corr, dtype=bool)),
                cbar_kws={"label": "Pearson r"}, ax=ax)
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
    return _save(fig, out)


def metric_comparison(metrics: pd.DataFrame, out: Path,
                      cols=("Accuracy", "Precision", "Recall", "F1", "ROC-AUC")) -> Path:
    cols = list(cols)
    fig, ax = plt.subplots(figsize=(13, 6))
    x, width = np.arange(len(cols)), 0.8 / len(metrics)
    colors = plt.cm.Set2(np.linspace(0, 1, len(metrics)))
    for i, (name, row) in enumerate(metrics.iterrows()):
        ax.bar(x + i * width, row[cols].values, width, label=name, color=colors[i],
               edgecolor="black", linewidth=0.4)
    ax.set_xticks(x + width * (len(metrics) - 1) / 2, cols)
    ax.set_ylim(0.5, 0.85)
    ax.set_ylabel("Score")
    ax.set_title("Multi-Metric Comparison — All Models", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, out)


def roc_curves(y_test, probas: dict[str, np.ndarray], aucs: dict[str, float], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 7))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={aucs[name]:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance (AUC=0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    return _save(fig, out)


def _cm_heatmap(ax, cm, title, cbar=False):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS,
                cbar=cbar, linewidths=1, ax=ax)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")


def confusion_best(cm: np.ndarray, name: str, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    _cm_heatmap(ax, cm, f"Confusion Matrix — {name}", cbar=True)
    for (r, c), tag in {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}.items():
        ax.text(c + 0.5, r + 0.75, tag, ha="center", color="grey", fontweight="bold")
    return _save(fig, out)


def confusion_grid(cms: dict[str, np.ndarray], f1s: dict[str, float], out: Path) -> Path:
    n = len(cms)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    axes = np.atleast_1d(axes).ravel()
    for a, (name, cm) in zip(axes, cms.items()):
        _cm_heatmap(a, cm, f"{name}\nF1 = {f1s[name]:.4f}")
    for a in axes[n:]:
        a.set_visible(False)
    fig.tight_layout()
    return _save(fig, out)


def tree_importance(imp: pd.DataFrame, out: Path) -> Path:
    n = imp.shape[1]
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 5.5), squeeze=False)
    for a, name in zip(axes[0], imp.columns):
        s = imp[name].sort_values()
        a.barh(s.index, s.values, color=[POS if v == s.max() else NEG for v in s.values],
               edgecolor="black", linewidth=0.5)
        a.axvline(s.mean(), color="navy", ls="--", lw=1)
        a.set_title(name, fontweight="bold", fontsize=10)
    fig.suptitle("Tree-Based Feature Importance (mean impurity decrease)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, out)


def permutation_importance_plot(perm: pd.DataFrame, model_name: str, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(perm["feature"], perm["mean_f1_drop"], xerr=perm["std"], capsize=4,
            color=[POS if v > 0 else "#BDBDBD" for v in perm["mean_f1_drop"]],
            edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="black", lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean drop in F1 when feature is shuffled")
    ax.set_title(f"Permutation Importance — {model_name}", fontsize=12, fontweight="bold")
    return _save(fig, out)


def aggregate_rank_plot(rank: pd.Series, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 6))
    rank.sort_values(ascending=False).plot(kind="barh", ax=ax, color=NEG, edgecolor="black")
    ax.invert_xaxis()
    ax.set_xlabel("Average rank across tree models (lower = more important)")
    ax.set_title("Aggregate Feature Ranking", fontsize=12, fontweight="bold")
    return _save(fig, out)
