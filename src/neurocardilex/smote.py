"""Dependency-free SMOTE (Synthetic Minority Over-sampling Technique).

Implemented with scikit-learn's ``NearestNeighbors`` so the project does not
need ``imbalanced-learn``. Reference: Chawla et al., JAIR 16 (2002) 321-357.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def smote(
    X: np.ndarray,
    y: np.ndarray,
    k: int = 5,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Oversample the minority class of a binary problem until classes are balanced.

    Each synthetic sample is ``x + u * (x_nn - x)`` where ``x`` is a random
    minority sample, ``x_nn`` one of its ``k`` nearest minority neighbours and
    ``u ~ U(0, 1)``. Apply to the **training split only** to avoid leakage.

    Returns a shuffled ``(X_resampled, y_resampled)``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    rng = np.random.default_rng(random_state)

    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        raise ValueError("smote() supports binary targets only")
    minority = classes[np.argmin(counts)]
    n_new = int(counts.max() - counts.min())
    if n_new == 0:
        return X.copy(), y.copy()

    X_min = X[y == minority]
    if len(X_min) < 2:
        raise ValueError("Need at least 2 minority samples for SMOTE")
    k_eff = min(k, len(X_min) - 1)

    nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(X_min)
    _, neighbours = nn.kneighbors(X_min)
    neighbours = neighbours[:, 1:]  # drop self

    base = rng.integers(0, len(X_min), size=n_new)
    pick = neighbours[base, rng.integers(0, k_eff, size=n_new)]
    gap = rng.random((n_new, 1))
    X_syn = X_min[base] + gap * (X_min[pick] - X_min[base])

    X_res = np.vstack([X, X_syn])
    y_res = np.concatenate([y, np.full(n_new, minority, dtype=y.dtype)])
    perm = rng.permutation(len(X_res))
    return X_res[perm], y_res[perm]
