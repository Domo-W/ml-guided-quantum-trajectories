"""Small-system oracle and channel checks used by the CLI, not the study matrix."""

from __future__ import annotations

from typing import Any

import numpy as np

from bogqt.config import ExperimentConfig
from bogqt.mixing import mixture, rotate_kraus
from bogqt.reference import discrete_expectation, exact_backward_operators
from bogqt.trajectories import Simulation, run_trajectories


def oracle_check(
    config: ExperimentConfig, *, trajectories: int = 16, force: bool = False
) -> dict[str, Any]:
    simulation = Simulation(config)
    n_steps = simulation.cache.n_steps
    n_spins = simulation.cache.n_spins
    dim = simulation.cache.dim
    nbytes = n_steps * n_spins * dim * dim * 16
    if nbytes > 512 * 1024**2 and not force:
        raise RuntimeError(
            f"Exact dense oracle would allocate about {nbytes / 1024**2:.0f} MiB. "
            "Use N<=6 or pass --force."
        )
    posts, initial = exact_backward_operators(
        simulation.cache.U_half_numpy,
        simulation.cache.z_numpy,
        simulation.cache.probability,
        simulation.cache.observable_numpy,
        n_steps,
    )
    psi0 = simulation.cache.initial_state_numpy()
    predicted = float(np.real(np.vdot(psi0, initial @ psi0)))
    discrete = discrete_expectation(simulation.cache)
    result = run_trajectories(
        simulation,
        simulation.initial_psi(trajectories),
        method="oracle",
        dense_posts=posts,
        seed=config.benchmark.seed,
    )
    deviation = np.abs(result.observables - predicted)
    channel = _random_guide_channel_error(simulation, seed=config.benchmark.seed)
    passed = bool(
        np.max(deviation) < 1e-8
        and abs(predicted - discrete) < 1e-8
        and channel < 1e-8
        and result.n_fallback == 0
    )
    return {
        "passed": passed,
        "discrete_reference": discrete,
        "oracle_initial_expectation": predicted,
        "max_trajectory_deviation": float(np.max(deviation)),
        "mean_trajectory": float(np.mean(result.observables)),
        "channel_discrepancy": channel,
        "fallback_count": result.n_fallback,
        "trajectories": trajectories,
        "n_spins": n_spins,
        "n_steps": n_steps,
    }


def _random_guide_channel_error(simulation: Simulation, seed: int) -> float:
    rng = np.random.default_rng(seed)
    psi = simulation.cache.psi_from_numpy(_random_states(simulation.cache.dim, 4, rng))
    coeffs = torch_coeffs(simulation, rng.normal(size=simulation.basis.size))
    branches = simulation.cache.kraus_branches(psi, 0)

    def apply_guide(state):
        return simulation.basis.apply_operator(coeffs, state)

    mixing = simulation.config.mixing
    rotation = rotate_kraus(
        branches,
        apply_guide,
        degeneracy_tol=mixing.degeneracy_tol,
        probability_tol=mixing.probability_tol,
        eig_residual_tol=mixing.eig_residual_tol,
        hermiticity_tol=mixing.hermiticity_tol,
    )
    difference = mixture(rotation.branches) - mixture(branches)
    return float(difference.abs().max().detach().cpu())


def _random_states(dim: int, count: int, rng: np.random.Generator) -> np.ndarray:
    raw = rng.normal(size=(count, dim)) + 1j * rng.normal(size=(count, dim))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    return raw.astype(np.complex128)


def torch_coeffs(simulation: Simulation, values: np.ndarray):
    import torch

    return torch.as_tensor(
        np.asarray(values, dtype=np.float64), device=simulation.device, dtype=torch.float64
    )
