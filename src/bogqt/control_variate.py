"""Martingale control variate on the original dephasing branches.

For a frozen guide evaluated after one original noise update,

    d = g(chosen branch) - sum_a <K_a psi| G |K_a psi>.

The sum is the exact conditional expectation over the two original branches.
A zero-probability branch contributes through that unnormalized quadratic form,
so the correction never divides by a zero norm. Conditional on the current
state, d has mean zero even when the guide is wrong. The estimator is the
average of Y - beta Z with Z the sum of these increments.

beta = 1 is the default. A calibrated beta is Cov(Y, Z) / Var(Z) estimated on
a separate pilot and then frozen. Fitting beta on the production replicates
would reuse the same observations that are being scored.
"""

from __future__ import annotations

import numpy as np
import torch


def quadratic_forms(states: torch.Tensor, guided_states: torch.Tensor) -> torch.Tensor:
    """Real ``<state|G|state>`` for unnormalized states of shape (batch, dim, branches)."""
    return torch.sum(states.conj() * guided_states, dim=1).real


def branch_increments(quadratic: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
    """Increment for each original branch.

    ``quadratic`` and ``probabilities`` have shape (batch, 2). The increment of
    a zero-probability branch is unused by the sampler.
    """
    quad_sum = quadratic.sum(dim=-1, keepdim=True)
    safe = probabilities > 1e-18
    normalized = torch.where(
        safe, quadratic / probabilities.clamp_min(1e-30), torch.zeros_like(quadratic)
    )
    return normalized - quad_sum


def estimate_beta(observables: np.ndarray, corrections: np.ndarray) -> float:
    """Frozen slope from an independent calibration pilot."""
    values = np.asarray(observables, dtype=np.float64)
    shifts = np.asarray(corrections, dtype=np.float64)
    if values.size < 2:
        raise ValueError("beta calibration needs at least two trajectories")
    variance = float(np.var(shifts, ddof=1))
    if variance < 1e-18:
        return 0.0
    covariance = float(np.cov(values, shifts, ddof=1)[0, 1])
    return covariance / variance


def apply_control_variate(
    observables: np.ndarray,
    corrections: np.ndarray,
    beta: float,
) -> np.ndarray:
    return np.asarray(observables, dtype=np.float64) - float(beta) * np.asarray(
        corrections, dtype=np.float64
    )
