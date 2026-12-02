"""Continuous Lindblad reference and exact discrete-channel checks.

The continuous solver uses the same dense operators as the trajectory code:
L_i = sqrt(gamma) Z_i. The discrete reference applies the trajectory unitary and
the same local dephasing channel, so sampler error and time-step error stay
separate. Exact dense backward operators are for tiny systems; they are the
oracle used to check that perfect equalization removes trajectory variance.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bogqt.channels import OperatorCache, expectation_value, propagate_density
from bogqt.config import ExperimentConfig


def discrete_expectation(
    cache: OperatorCache,
    *,
    n_steps: int | None = None,
    rho0: np.ndarray | None = None,
    observable: np.ndarray | None = None,
) -> float:
    density = (
        cache.initial_density_numpy()
        if rho0 is None
        else np.array(rho0, dtype=np.complex128, copy=True)
    )
    evolved = propagate_density(
        density,
        cache.U_half_numpy,
        cache.probability,
        cache.z_numpy,
        cache.n_steps if n_steps is None else n_steps,
    )
    operator = cache.observable_numpy if observable is None else observable
    return expectation_value(operator, evolved)


def discrete_final_density(
    cache: OperatorCache,
    *,
    n_steps: int | None = None,
    rho0: np.ndarray | None = None,
) -> np.ndarray:
    density = (
        cache.initial_density_numpy()
        if rho0 is None
        else np.array(rho0, dtype=np.complex128, copy=True)
    )
    return propagate_density(
        density,
        cache.U_half_numpy,
        cache.probability,
        cache.z_numpy,
        cache.n_steps if n_steps is None else n_steps,
    )


def exact_backward_operators(
    unitary: np.ndarray,
    z_matrices: list[np.ndarray],
    probability: float,
    observable: np.ndarray,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Post-noise Heisenberg operators and the operator at time zero.

    ``posts[step, site]`` is the exact remaining observable immediately after
    the dephasing update on ``site``, before every later substep. The returned
    initial operator is the full adjoint pullback, so its expectation on the
    initial state equals the discrete-channel observable.
    """
    current = np.array(observable, dtype=np.complex128, copy=True)
    dim = current.shape[0]
    n_spins = len(z_matrices)
    posts = np.empty((n_steps, n_spins, dim, dim), dtype=np.complex128)
    dagger = np.conjugate(unitary.T)
    for step in reversed(range(n_steps)):
        current = dagger @ current @ unitary
        for site in reversed(range(n_spins)):
            posts[step, site] = current
            z_matrix = z_matrices[site]
            current = probability * current + (1.0 - probability) * (z_matrix @ current @ z_matrix)
        current = dagger @ current @ unitary
    return posts, current


def _qutip():
    import qutip as qt

    return qt


def _mesolve(
    hamiltonian, rho0, tlist, collapse, observables, *, rtol: float, atol: float, nsteps: int
):
    qt = _qutip()
    version_parts = []
    for part in str(qt.__version__).split("."):
        digits = "".join(character for character in part if character.isdigit())
        if not digits:
            break
        version_parts.append(int(digits))
    version = tuple(version_parts[:2])
    if version >= (5, 0):
        # QuTiP 5 takes expectation operators as a keyword-only argument.
        options = {
            "rtol": rtol,
            "atol": atol,
            "nsteps": int(nsteps),
            "progress_bar": "",
            "store_states": False,
        }
        return qt.mesolve(
            hamiltonian,
            rho0,
            tlist,
            collapse,
            e_ops=observables,
            options=options,
        )
    options = qt.Options(
        rtol=rtol,
        atol=atol,
        nsteps=int(nsteps),
        store_states=False,
        progress_bar=None,
    )
    return qt.mesolve(hamiltonian, rho0, tlist, collapse, observables, options=options)


def continuous_expectation(
    config: ExperimentConfig,
    cache: OperatorCache,
    *,
    rtol: float | None = None,
    atol: float | None = None,
    nsteps: int | None = None,
) -> float:
    """Final observable from QuTiP's adaptive Lindblad solver."""
    qt = _qutip()
    n_spins = config.physics.n_spins
    dims = [[2] * n_spins, [2] * n_spins]
    hamiltonian_qobj = qt.Qobj(np.array(cache.hamiltonian_numpy, copy=True), dims=dims)
    rho0 = qt.Qobj(cache.initial_density_numpy(), dims=dims)
    observable = qt.Qobj(np.array(cache.observable_numpy, copy=True), dims=dims)
    collapse = []
    scale = float(np.sqrt(config.physics.gamma))
    if scale > 0:
        collapse = [
            scale * qt.Qobj(np.array(z_matrix, copy=True), dims=dims) for z_matrix in cache.z_numpy
        ]
    result = _mesolve(
        hamiltonian_qobj,
        rho0,
        [0.0, float(config.physics.final_time)],
        collapse,
        [observable],
        rtol=config.reference.qutip_rtol if rtol is None else rtol,
        atol=config.reference.qutip_atol if atol is None else atol,
        nsteps=config.reference.qutip_nsteps if nsteps is None else nsteps,
    )
    return float(np.real(np.asarray(result.expect[0])[-1]))


def reference_pair(config: ExperimentConfig, cache: OperatorCache) -> dict[str, Any]:
    """Both references and the discretization gap between them."""
    discrete = discrete_expectation(cache)
    continuous = continuous_expectation(config, cache)
    gap = float(continuous - discrete)
    return {
        "discrete": discrete,
        "continuous": continuous,
        "discretization_bias": gap,
        "bias_abs": abs(gap),
        "within_bias_allocation": abs(gap) < config.benchmark.bias_allocation,
    }


def solver_stability(config: ExperimentConfig, cache: OperatorCache) -> dict[str, Any]:
    """Compare a looser solve with the configured tight solve."""
    tight = continuous_expectation(config, cache)
    loose = continuous_expectation(
        config,
        cache,
        rtol=max(config.reference.qutip_rtol * 100.0, 1e-6),
        atol=max(config.reference.qutip_atol * 100.0, 1e-6),
    )
    difference = abs(tight - loose)
    return {
        "tight": tight,
        "loose": loose,
        "difference": difference,
        "stable": difference < config.reference.stability_tol,
        "stability_tol": config.reference.stability_tol,
    }
