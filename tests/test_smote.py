import numpy as np
import pytest

from neurocardilex.smote import smote


def _imbalanced(n_major=200, n_minor=50, seed=1):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0, 1, (n_major, 3)), rng.normal(3, 1, (n_minor, 3))])
    y = np.array([0] * n_major + [1] * n_minor)
    return X, y


def test_balances_classes():
    X, y = _imbalanced()
    Xr, yr = smote(X, y)
    _, counts = np.unique(yr, return_counts=True)
    assert counts[0] == counts[1] == 200
    assert Xr.shape == (400, 3)


def test_synthetic_points_stay_inside_minority_hull():
    X, y = _imbalanced()
    Xr, yr = smote(X, y)
    X_min = X[y == 1]
    syn = Xr[yr == 1]
    assert (syn.min(axis=0) >= X_min.min(axis=0) - 1e-9).all()
    assert (syn.max(axis=0) <= X_min.max(axis=0) + 1e-9).all()


def test_original_samples_preserved():
    X, y = _imbalanced()
    Xr, _ = smote(X, y)
    original = {tuple(r) for r in X}
    assert original <= {tuple(r) for r in Xr}


def test_deterministic_with_seed():
    X, y = _imbalanced()
    a = smote(X, y, random_state=7)
    b = smote(X, y, random_state=7)
    np.testing.assert_array_equal(a[0], b[0])


def test_already_balanced_is_noop():
    X = np.arange(8, dtype=float).reshape(4, 2)
    y = np.array([0, 1, 0, 1])
    Xr, yr = smote(X, y)
    np.testing.assert_array_equal(Xr, X)


def test_rejects_multiclass():
    with pytest.raises(ValueError):
        smote(np.zeros((3, 2)), np.array([0, 1, 2]))
