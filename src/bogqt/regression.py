"""Ridge fit of a real feature-propagation matrix.

The model is E[f(t+delta) | psi_t] ≈ M f(psi_t). The identity feature is fixed
at one, so the first row of M is the first unit vector. ``ridge_target=full``
penalizes M itself. ``ridge_target=increment`` penalizes M - I, which is the
same model class at lambda = 0 and a better-conditioned target for a short
step when lambda is positive. Coefficients are returned in the raw Pauli basis
even if columns were standardized for the solve.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.linear_model import Ridge


def feature_rmse(
    propagation: np.ndarray, features_in: np.ndarray, features_out: np.ndarray
) -> float:
    predicted = (
        np.asarray(features_in, dtype=np.float64) @ np.asarray(propagation, dtype=np.float64).T
    )
    error = predicted - np.asarray(features_out, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(error))))


def observable_mae(
    propagation: np.ndarray,
    features_in: np.ndarray,
    observables: np.ndarray,
    observable_index: int,
    n_blocks: int,
) -> float:
    predicted = propagate_features(propagation, features_in, n_blocks)[:, observable_index]
    return float(np.mean(np.abs(predicted - np.asarray(observables, dtype=np.float64))))


def propagate_features(propagation: np.ndarray, features: np.ndarray, n_blocks: int) -> np.ndarray:
    out = np.array(features, dtype=np.float64, copy=True)
    transpose = np.asarray(propagation, dtype=np.float64).T
    for _ in range(n_blocks):
        out = out @ transpose
    return out


def training_scale(features: np.ndarray) -> np.ndarray:
    """Column scales for non-identity features. The identity column stays 1."""
    scale = np.std(np.asarray(features, dtype=np.float64), axis=0, ddof=0)
    scale[0] = 1.0
    scale[scale < 1e-8] = 1.0
    return scale


def fit_propagation_matrix(
    features_in: np.ndarray,
    features_out: np.ndarray,
    ridge_lambda: float,
    *,
    fix_identity: bool = True,
    increment: bool = False,
    scale: np.ndarray | None = None,
) -> np.ndarray:
    """Return M in the physical feature basis. Uses a ridge solve, not an inverse."""
    incoming = np.asarray(features_in, dtype=np.float64)
    outgoing = np.asarray(features_out, dtype=np.float64)
    if incoming.shape != outgoing.shape or incoming.ndim != 2:
        raise ValueError("feature matrices must have the same shape (states, features)")
    if ridge_lambda < 0:
        raise ValueError("ridge lambda must be non-negative")
    if scale is not None:
        width = np.asarray(scale, dtype=np.float64).copy()
        width[0] = 1.0
        width = np.maximum(width, 1e-8)
        incoming = incoming / width
        outgoing = outgoing / width
    else:
        width = None
    width_features = incoming.shape[1]
    targets = list(range(1, width_features)) if fix_identity else list(range(width_features))
    target_out = outgoing[:, targets]
    if increment:
        target_out = target_out - incoming[:, targets]
    solved = _ridge_right_factor(incoming, target_out, ridge_lambda)
    if increment:
        solved = solved + np.eye(width_features, dtype=np.float64)[:, targets]
    propagation = np.zeros((width_features, width_features), dtype=np.float64)
    if fix_identity:
        propagation[0, 0] = 1.0
    propagation[np.ix_(targets, range(width_features))] = solved.T
    if width is not None:
        propagation = width[:, None] * propagation / width[None, :]
        if fix_identity:
            propagation[0, :] = 0.0
            propagation[0, 0] = 1.0
    return propagation


def select_lambda(
    train_in: np.ndarray,
    train_out: np.ndarray,
    validation_in: np.ndarray,
    validation_out: np.ndarray,
    lambdas: Sequence[float],
    *,
    fix_identity: bool,
    increment: bool,
    scale: np.ndarray | None,
) -> dict[str, object]:
    """Pick the lambda with the smallest validation one-step RMSE. Ties prefer stronger ridge."""
    records = []
    best: tuple[float, float, np.ndarray] | None = None
    for value in lambdas:
        propagation = fit_propagation_matrix(
            train_in,
            train_out,
            float(value),
            fix_identity=fix_identity,
            increment=increment,
            scale=scale,
        )
        score = feature_rmse(propagation, validation_in, validation_out)
        records.append({"lambda": float(value), "validation_one_step_rmse": score})
        if (
            best is None
            or score < best[0] - 1e-15
            or (abs(score - best[0]) <= 1e-15 and float(value) > best[1])
        ):
            best = (score, float(value), propagation)
    if best is None:
        raise ValueError("ridge_lambdas is empty")
    return {
        "lambda": best[1],
        "validation_one_step_rmse": best[0],
        "propagation_matrix": best[2],
        "selection_metric": "one_step_feature_rmse",
        "candidates": records,
    }


def _ridge_right_factor(
    features_in: np.ndarray, targets: np.ndarray, ridge_lambda: float
) -> np.ndarray:
    """Return W with shape (features, targets) such that targets ≈ features_in @ W."""
    if ridge_lambda == 0:
        factor, *_ = np.linalg.lstsq(features_in, targets, rcond=None)
        return np.asarray(factor, dtype=np.float64)
    model = Ridge(alpha=float(ridge_lambda), fit_intercept=False, solver="cholesky")
    model.fit(features_in, targets)
    coef = np.asarray(model.coef_, dtype=np.float64)
    if coef.ndim == 1:
        coef = coef.reshape(1, -1)
    return coef.T
