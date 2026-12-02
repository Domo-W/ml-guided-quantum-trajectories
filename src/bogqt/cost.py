"""Sample-count and cost accounting.

The planning model is MSE ≈ bias² + variance / M. It chooses a production
count. Reported costs use measured wall-clock times. The linear model
T ≈ tau * M is stored only as a labeled approximation.
"""

from __future__ import annotations

import math

import numpy as np

from bogqt.errors import BiasExceedsTarget


def trajectories_for_target(
    variance: float,
    bias: float,
    target_rmse: float,
) -> int:
    """Smallest M such that bias² + variance / M is at most target_rmse²."""
    if target_rmse <= 0:
        raise ValueError("target_rmse must be positive")
    if variance < 0:
        raise ValueError("variance must be non-negative")
    budget = target_rmse**2 - bias**2
    if budget <= 0:
        raise BiasExceedsTarget(
            f"bias {bias} already exceeds target RMSE {target_rmse}; "
            "more trajectories cannot fix it"
        )
    if variance == 0:
        return 1
    return max(1, int(math.ceil(variance / budget)))


def sample_variance(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        raise ValueError("variance needs at least two samples")
    return float(np.var(array, ddof=1))


def rmse(estimates: np.ndarray, reference: float) -> float:
    errors = np.asarray(estimates, dtype=np.float64) - reference
    return float(np.sqrt(np.mean(np.square(errors))))


def jackknife_rmse(estimates: np.ndarray, reference: float) -> tuple[float, float]:
    """RMSE across replicates and a jackknife standard error."""
    errors = np.square(np.asarray(estimates, dtype=np.float64) - reference)
    count = errors.size
    if count < 2:
        raise ValueError("jackknife needs at least two replicates")
    full = float(np.sqrt(np.mean(errors)))
    leave = np.empty(count, dtype=np.float64)
    for index in range(count):
        kept = np.delete(errors, index)
        leave[index] = np.sqrt(np.mean(kept))
    centered = leave - np.mean(leave)
    standard_error = float(np.sqrt((count - 1) / count * np.sum(np.square(centered))))
    return full, standard_error


def single_answer_cost(preparation_seconds: float, sampling_seconds: float) -> float:
    """Cost of one requested answer. Preparation is not divided across replicates."""
    return float(preparation_seconds) + float(sampling_seconds)


def approximate_linear_cost(
    preparation_seconds: float,
    seconds_per_trajectory: float,
    variance: float,
    bias: float,
    target_rmse: float,
) -> dict[str, float | int | str]:
    count = trajectories_for_target(variance, bias, target_rmse)
    return {
        "kind": "linear_approximation",
        "epsilon": float(target_rmse),
        "trajectories": count,
        "seconds_per_trajectory": float(seconds_per_trajectory),
        "cost_seconds": float(preparation_seconds) + float(seconds_per_trajectory) * count,
    }
