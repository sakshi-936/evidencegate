"""Spec for the M4 logistic-regression gate in src/evidencegate/gate/learned.py (written by Sakshi).

These tests were written first, from the agreed interface:
    fit_gate(X, y, seed, C=1.0) -> fitted Pipeline (StandardScaler + LogisticRegression)
    score_gate(model, X)        -> P(sufficient) per row, shape (n,)
    gate_weights(model, names)  -> {feature: standardized coefficient, ..., "intercept": b}
"""

import numpy as np
import pytest

from evidencegate.evaluate import auroc
from evidencegate.gate.learned import fit_gate, gate_weights, score_gate

FEATURES = ["signal", "noise_a", "noise_b"]


def make_data(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Feature 0 decides the label (plus a little noise); features 1 and 2 are pure noise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = X[:, 0] + 0.3 * rng.normal(size=n) > 0
    return X, y


def test_scores_are_probabilities_one_per_row() -> None:
    X, y = make_data()
    p = score_gate(fit_gate(X, y, seed=42), X[:17])
    assert isinstance(p, np.ndarray)
    assert p.shape == (17,)
    assert np.all((p >= 0.0) & (p <= 1.0))


def test_high_score_means_sufficient() -> None:
    # Direction matters: the gate abstains on LOW scores, so P must be P(sufficient), not P(insufficient).
    X, y = make_data()
    X_test, y_test = make_data(seed=1)
    p = score_gate(fit_gate(X, y, seed=42), X_test)
    assert auroc(p.tolist(), y_test.tolist()) > 0.95


def test_weights_name_every_feature_and_find_the_signal() -> None:
    X, y = make_data()
    w = gate_weights(fit_gate(X, y, seed=42), FEATURES)
    assert set(w) == {*FEATURES, "intercept"}
    assert all(isinstance(v, float) for v in w.values())
    assert w["signal"] > 0
    assert w["signal"] > 3 * max(abs(w["noise_a"]), abs(w["noise_b"]))


def test_same_seed_same_scores() -> None:
    X, y = make_data()
    a = score_gate(fit_gate(X, y, seed=42), X)
    b = score_gate(fit_gate(X, y, seed=42), X)
    np.testing.assert_array_equal(a, b)


def test_feature_scale_does_not_matter() -> None:
    # The scaler is inside the pipeline: multiplying a feature by 1000 must not change predictions
    # (up to tiny floating-point differences), and its standardized weight stays the same.
    X, y = make_data()
    X_big = X.copy()
    X_big[:, 0] *= 1000
    p, p_big = score_gate(fit_gate(X, y, seed=42), X), score_gate(fit_gate(X_big, y, seed=42), X_big)
    np.testing.assert_allclose(p, p_big, atol=1e-6)
    w, w_big = gate_weights(fit_gate(X, y, seed=42), FEATURES), gate_weights(fit_gate(X_big, y, seed=42), FEATURES)
    assert w["signal"] == pytest.approx(w_big["signal"], abs=1e-4)


def test_stronger_regularization_shrinks_weights() -> None:
    X, y = make_data()
    loose = gate_weights(fit_gate(X, y, seed=42, C=1.0), FEATURES)
    tight = gate_weights(fit_gate(X, y, seed=42, C=0.01), FEATURES)
    assert abs(tight["signal"]) < abs(loose["signal"])


def test_fit_rejects_mismatched_lengths() -> None:
    X, y = make_data()
    with pytest.raises(ValueError):
        fit_gate(X, y[:-1], seed=42)


def test_fit_rejects_single_class() -> None:
    X, _ = make_data()
    with pytest.raises(ValueError):
        fit_gate(X, np.ones(len(X), dtype=bool), seed=42)


def test_weights_reject_wrong_number_of_names() -> None:
    X, y = make_data()
    with pytest.raises(ValueError):
        gate_weights(fit_gate(X, y, seed=42), FEATURES[:2])
