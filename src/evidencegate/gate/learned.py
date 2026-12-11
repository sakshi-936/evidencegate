"""M4: learned logistic-regression gate. Written by Sakshi (Claude only reviews)."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def fit_gate(X: np.ndarray, y: np.ndarray, seed: int, C: float = 1.0) -> Pipeline:
    """Train M4: standardise each feature, then fit logistic regression.

    X has one row per question and one column per feature.
    y is True when the evidence is sufficient.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=bool)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array: one row per question, one column per feature.")
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows.")
    if len(np.unique(y)) < 2:
        raise ValueError("y must contain both sufficient and insufficient examples.")

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=C, random_state=seed)),
    ])
    model.fit(X, y)
    return model


def score_gate(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Probability that the evidence is sufficient, one value per row."""
    X = np.asarray(X, dtype=float)
    lr = model.named_steps["lr"]
    sufficient_column = list(lr.classes_).index(True)
    return model.predict_proba(X)[:, sufficient_column]


def gate_weights(model: Pipeline, feature_names: list[str]) -> dict[str, float]:
    """Learned weight per feature (on the standardised scale), plus the intercept."""
    lr = model.named_steps["lr"]
    coefs = lr.coef_[0]
    if len(feature_names) != len(coefs):
        raise ValueError("Number of feature names must match the number of features.")
    weights = {name: float(c) for name, c in zip(feature_names, coefs)}
    weights["intercept"] = float(lr.intercept_[0])
    return weights