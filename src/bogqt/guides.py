"""Backward guides in a fixed Pauli basis.

The equation-derived guide is the orthogonal projection of the adjoint of the
discrete symmetric channel onto that basis. It is not a generator Trotterization
and it is not an implementation of DO-QSD. The learned guide uses the same
substep projection inside a model block, but the coefficient vector at each
block boundary comes from the fitted propagation matrix:

    a_T = e_O
    a_k = M.T a_{k+1}

M acts on column feature vectors, so one forward step is f -> M f.

An elementary bound for this rotation: if G equalizes its own normalized branch
predictions and the exact remaining-time operator B* satisfies ||B* - G||_op <= eta,
the exact conditional predictions on the two branches differ only through that
operator error and their conditional variance is at most eta^2. Summing those
bounds along the trajectory is a martingale upper bound on the final variance
for a fixed initial state. It is loose, it is not implied by a regression RMSE,
and numerical fallbacks need extra residual terms. Scaling G by a positive
constant or adding an identity shift can leave the mixing unchanged, so those
changes are not directional guide-error tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bogqt.features import FeatureBasis


@dataclass(frozen=True)
class GuideTables:
    """Grid coefficients and the post-noise coefficient used by each local update."""

    grid: np.ndarray
    post_noise: np.ndarray
    kind: str

    def __post_init__(self) -> None:
        if self.post_noise.ndim != 3:
            raise ValueError("post_noise must have shape (n_steps, n_spins, d)")
        if self.grid.ndim != 2 or self.grid.shape[-1] != self.post_noise.shape[-1]:
            raise ValueError("grid and post_noise feature dimensions differ")


def dephasing_scales(basis: FeatureBasis, site: int, probability: float) -> np.ndarray:
    """Diagonal adjoint of one exact dephasing channel, in the Pauli basis.

    Identity and Z-type strings are unchanged. Any string with X or Y on this
    site is multiplied by ``2p - 1 = exp(-2 gamma dt)``.
    """
    signs = basis.conjugation_signs(site)
    decay = 2.0 * probability - 1.0
    return np.where(signs > 0.0, 1.0, decay).astype(np.float64)


def projected_unitary_adjoint(basis: FeatureBasis, unitary: np.ndarray) -> np.ndarray:
    """Matrix D such that coefficients transform as ``a_before = D a_after``."""
    dagger = np.conjugate(unitary.T)
    projected = np.empty((basis.size, basis.size), dtype=np.float64)
    for index, term in enumerate(basis.terms):
        pulled = dagger @ term.dense() @ unitary
        projected[:, index] = basis.coefficients_of_dense(pulled)
    return projected


def step_superoperator(
    basis: FeatureBasis,
    unitary: np.ndarray,
    probability: float,
) -> np.ndarray:
    """One full symmetric step. ``a_before = S a_after`` and ``M_true = S.T``."""
    half = projected_unitary_adjoint(basis, unitary)
    scales = [dephasing_scales(basis, site, probability) for site in range(basis.n_spins)]
    superoperator = half.copy()
    for site in reversed(range(basis.n_spins)):
        superoperator = scales[site][:, None] * superoperator
    return half @ superoperator


def coefficient_growth(grid: np.ndarray) -> dict[str, float]:
    norms = np.linalg.norm(np.asarray(grid, dtype=np.float64), axis=1)
    return {
        "initial_l2": float(norms[0]),
        "final_l2": float(norms[-1]),
        "max_l2": float(norms.max()),
    }


def operator_norm(matrix: np.ndarray) -> float:
    singular = np.linalg.svd(matrix, compute_uv=False)
    return float(singular[0])


def conditional_variance_bound(operator_error: float) -> float:
    """At most eta^2 when equalization is exact and ||B* - G||_op <= eta."""
    if operator_error < 0:
        raise ValueError("operator error must be non-negative")
    return float(operator_error) ** 2


def trajectory_variance_bound(operator_errors: np.ndarray, fallback_residual: float = 0.0) -> float:
    """Loose sum of per-update conditional bounds, plus an optional residual term."""
    errors = np.asarray(operator_errors, dtype=np.float64)
    if np.any(errors < 0) or fallback_residual < 0:
        raise ValueError("bounds must be non-negative")
    return float(np.sum(np.square(errors)) + fallback_residual)


def _pullback_steps(
    a_end: np.ndarray,
    half_adjoint: np.ndarray,
    scales: list[np.ndarray],
    n_steps: int,
) -> np.ndarray:
    """Post-noise coefficients obtained by pulling ``a_end`` backward through ``n_steps``."""
    n_spins = len(scales)
    posts = np.empty((n_steps, n_spins, a_end.shape[0]), dtype=np.float64)
    coeffs = np.array(a_end, dtype=np.float64, copy=True)
    for step in reversed(range(n_steps)):
        coeffs = half_adjoint @ coeffs
        for site in reversed(range(n_spins)):
            posts[step, site] = coeffs
            coeffs = scales[site] * coeffs
        coeffs = half_adjoint @ coeffs
    return posts


def equation_guide(
    basis: FeatureBasis,
    unitary: np.ndarray,
    probability: float,
    n_steps: int,
    observable: np.ndarray,
) -> GuideTables:
    half = projected_unitary_adjoint(basis, unitary)
    scales = [dephasing_scales(basis, site, probability) for site in range(basis.n_spins)]
    step = step_superoperator(basis, unitary, probability)
    grid = np.empty((n_steps + 1, basis.size), dtype=np.float64)
    grid[-1] = np.asarray(observable, dtype=np.float64)
    for index in reversed(range(n_steps)):
        grid[index] = step @ grid[index + 1]
    posts = _pullback_steps(grid[-1], half, scales, n_steps)
    return GuideTables(grid=grid, post_noise=posts, kind="equation")


def learned_guide(
    basis: FeatureBasis,
    unitary: np.ndarray,
    probability: float,
    n_steps: int,
    block_steps: int,
    propagation: np.ndarray,
    observable: np.ndarray,
) -> GuideTables:
    """Block boundaries follow M.T. Substeps inside a block use the projected adjoint."""
    if n_steps % block_steps != 0:
        raise ValueError("n_steps must be divisible by block_steps")
    half = projected_unitary_adjoint(basis, unitary)
    scales = [dephasing_scales(basis, site, probability) for site in range(basis.n_spins)]
    n_blocks = n_steps // block_steps
    grid = np.empty((n_blocks + 1, basis.size), dtype=np.float64)
    grid[-1] = np.asarray(observable, dtype=np.float64)
    transpose = np.asarray(propagation, dtype=np.float64).T
    for index in reversed(range(n_blocks)):
        grid[index] = transpose @ grid[index + 1]
    posts = np.empty((n_steps, basis.n_spins, basis.size), dtype=np.float64)
    for block in range(n_blocks):
        start = block * block_steps
        block_posts = _pullback_steps(grid[block + 1], half, scales, block_steps)
        posts[start : start + block_steps] = block_posts
    full_grid = _repeat_grid(grid, block_steps, n_steps)
    return GuideTables(grid=full_grid, post_noise=posts, kind="learned")


def local_observable_guide(observable: np.ndarray, n_steps: int, n_spins: int) -> GuideTables:
    vector = np.asarray(observable, dtype=np.float64)
    grid = np.repeat(vector.reshape(1, -1), n_steps + 1, axis=0)
    posts = np.repeat(vector.reshape(1, 1, -1), n_steps, axis=0)
    posts = np.repeat(posts, n_spins, axis=1)
    return GuideTables(grid=grid, post_noise=posts, kind="local_observable")


def _repeat_grid(block_grid: np.ndarray, block_steps: int, n_steps: int) -> np.ndarray:
    """Store the block-start coefficient on every simulator step, plus the final vector."""
    expanded = np.empty((n_steps + 1, block_grid.shape[1]), dtype=np.float64)
    for block in range(block_grid.shape[0] - 1):
        start = block * block_steps
        expanded[start : start + block_steps] = block_grid[block]
    expanded[-1] = block_grid[-1]
    return expanded
