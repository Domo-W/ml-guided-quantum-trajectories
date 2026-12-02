import math

import numpy as np
import pytest
import torch

from bogqt.channels import apply_discrete_step, expectation_value
from bogqt.guides import (
    conditional_variance_bound,
    dephasing_scales,
    equation_guide,
    learned_guide,
    local_observable_guide,
    step_superoperator,
    trajectory_variance_bound,
)
from bogqt.mixing import mixture, normalized_guide_values, rotate_kraus
from bogqt.reference import discrete_expectation, exact_backward_operators
from bogqt.trajectories import Simulation, enumerate_trajectories, run_trajectories


def plus_state(n_spins: int = 1) -> np.ndarray:
    local = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    state = np.array([1.0], dtype=np.complex128)
    for _ in range(n_spins):
        state = np.kron(state, local)
    return state


def _dephasing(gamma=0.3):
    from bogqt.config import ExperimentConfig

    return ExperimentConfig.tiny().updated(
        physics={
            "n_spins": 1,
            "J": 0.0,
            "hx": 0.0,
            "hz": 0.0,
            "gamma": gamma,
            "observable_site_zero_based": 0,
            "final_time": 0.2,
        },
        numerics={"time_step": 0.05},
        learning={"short_horizon": 0.05, "feature_basis": "singles"},
    )


def test_one_spin_dephasing_matches_analytic_decay():
    config = _dephasing()
    simulation = Simulation(config)
    plus = plus_state(1)
    rho = np.outer(plus, plus.conj())
    discrete = discrete_expectation(simulation.cache, rho0=rho)
    expected = math.exp(-2.0 * config.physics.gamma * config.physics.final_time)
    assert discrete == pytest.approx(expected, abs=1e-12)
    table = local_observable_guide(simulation.observable_coefficients, simulation.cache.n_steps, 1)
    ensemble = enumerate_trajectories(
        simulation,
        simulation.cache.psi_from_numpy(plus),
        method="local_observable",
        guides=table,
    )
    ordinary = enumerate_trajectories(
        simulation,
        simulation.cache.psi_from_numpy(plus),
        method="ordinary",
    )
    assert ensemble.probabilities_sum == pytest.approx(1.0)
    assert ensemble.variance_observable == pytest.approx(0.0, abs=1e-12)
    assert ensemble.mean_observable == pytest.approx(expected, abs=1e-12)
    assert ordinary.mean_observable == pytest.approx(expected, abs=1e-12)
    assert ordinary.variance_observable > 1e-4


def test_mixing_equalizes_and_preserves_the_channel():
    config = _dephasing()
    simulation = Simulation(config)
    psi = simulation.cache.psi_from_numpy(plus_state(1))
    branches = simulation.cache.kraus_branches(psi, 0)
    coeffs = torch.as_tensor(simulation.observable_coefficients, dtype=torch.float64)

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
    assert not bool(rotation.fallback.any())
    decay = math.exp(-2.0 * config.physics.gamma * config.numerics.time_step)
    assert float(rotation.equalized_value[0]) == pytest.approx(decay, abs=1e-10)
    values = normalized_guide_values(rotation.branches, apply_guide)
    assert torch.allclose(values, rotation.equalized_value[:, None], atol=1e-10)
    assert float((mixture(rotation.branches) - mixture(branches)).abs().max()) < 1e-10


def test_identity_shift_keeps_the_centered_gram():
    from bogqt.config import ExperimentConfig

    simulation = Simulation(ExperimentConfig.tiny())
    rng = np.random.default_rng(4)
    raw = rng.normal(size=simulation.cache.dim) + 1j * rng.normal(size=simulation.cache.dim)
    raw /= np.linalg.norm(raw)
    psi = simulation.cache.psi_from_numpy(raw)
    branches = simulation.cache.kraus_branches(psi, 0)
    base = rng.normal(size=simulation.basis.size)
    shifted = base.copy()
    shifted[0] += 0.4

    def gram(coeffs):
        weight = torch.as_tensor(coeffs, dtype=torch.float64)

        def apply_guide(state):
            return simulation.basis.apply_operator(weight, state)

        guided = torch.stack(
            (apply_guide(branches[:, :, 0]), apply_guide(branches[:, :, 1])), dim=-1
        )
        guide_gram = torch.einsum("bdi,bdj->bij", branches.conj(), guided)
        state_gram = torch.einsum("bdi,bdj->bij", branches.conj(), branches)
        trace_a = torch.diagonal(state_gram, dim1=-2, dim2=-1).sum(-1).real
        trace_b = torch.diagonal(guide_gram, dim1=-2, dim2=-1).sum(-1).real
        centered = guide_gram - (trace_b / trace_a)[:, None, None].to(guide_gram.dtype) * state_gram
        return 0.5 * (centered + centered.mH)

    assert torch.allclose(gram(base), gram(shifted), atol=1e-10)


def test_enumerated_guided_channel_matches_density_matrix(tiny):
    config = tiny.updated(physics={"final_time": 0.05})
    simulation = Simulation(config)
    rng = np.random.default_rng(5)
    coeffs = rng.normal(size=(1, simulation.cache.n_spins, simulation.basis.size))
    from bogqt.guides import GuideTables

    table = GuideTables(np.zeros((2, simulation.basis.size)), coeffs, kind="learned")
    psi = simulation.initial_psi(1)
    ensemble = enumerate_trajectories(simulation, psi, method="learned_guide", guides=table)
    density = apply_discrete_step(
        simulation.cache.initial_density_numpy(),
        simulation.cache.U_half_numpy,
        simulation.cache.probability,
        simulation.cache.z_numpy,
    )
    assert ensemble.probabilities_sum == pytest.approx(1.0)
    assert np.allclose(ensemble.final_density, density, atol=1e-10)
    assert ensemble.n_fallback_events == 0


def test_oracle_and_equation_guides_remove_variance_on_two_spins(tiny):
    config = tiny.updated(physics={"final_time": 0.1})
    simulation = Simulation(config)
    posts, initial = exact_backward_operators(
        simulation.cache.U_half_numpy,
        simulation.cache.z_numpy,
        simulation.cache.probability,
        simulation.cache.observable_numpy,
        simulation.cache.n_steps,
    )
    predicted = float(
        np.real(
            np.vdot(
                simulation.cache.initial_state_numpy(),
                initial @ simulation.cache.initial_state_numpy(),
            )
        )
    )
    discrete = discrete_expectation(simulation.cache)
    assert predicted == pytest.approx(discrete, abs=1e-10)
    oracle = enumerate_trajectories(
        simulation,
        simulation.initial_psi(1),
        method="oracle",
        dense_posts=posts,
    )
    assert oracle.variance_observable == pytest.approx(0.0, abs=1e-10)
    assert oracle.mean_observable == pytest.approx(discrete, abs=1e-10)
    table = equation_guide(
        simulation.basis,
        simulation.cache.U_half_numpy,
        simulation.cache.probability,
        simulation.cache.n_steps,
        simulation.observable_coefficients,
    )
    equation = enumerate_trajectories(
        simulation, simulation.initial_psi(1), method="equation_guide", guides=table
    )
    assert equation.variance_observable == pytest.approx(0.0, abs=1e-8)
    assert equation.mean_observable == pytest.approx(discrete, abs=1e-8)
    sampled = run_trajectories(
        simulation,
        simulation.initial_psi(8),
        method="oracle",
        dense_posts=posts,
        seed=11,
    )
    assert np.max(np.abs(sampled.observables - discrete)) < 1e-10
    assert sampled.n_fallback == 0


def test_projection_propagates_complete_features_and_matches_learned_walk(tiny):
    simulation = Simulation(tiny.updated(physics={"final_time": 0.05}))
    rho = simulation.cache.initial_density_numpy()
    features_in = simulation.basis.expectations_of_rho(rho)
    features_out = simulation.basis.expectations_of_rho(
        apply_discrete_step(
            rho,
            simulation.cache.U_half_numpy,
            simulation.cache.probability,
            simulation.cache.z_numpy,
        )
    )
    superoperator = step_superoperator(
        simulation.basis, simulation.cache.U_half_numpy, simulation.cache.probability
    )
    assert np.allclose(features_out, superoperator.T @ features_in, atol=1e-10)
    scales = dephasing_scales(simulation.basis, 0, simulation.cache.probability)
    assert scales[simulation.basis.single_index(0, "X")] == pytest.approx(
        math.exp(-2.0 * tiny.physics.gamma * tiny.numerics.time_step)
    )
    assert scales[simulation.basis.single_index(0, "Z")] == pytest.approx(1.0)
    equation = equation_guide(
        simulation.basis,
        simulation.cache.U_half_numpy,
        simulation.cache.probability,
        simulation.cache.n_steps,
        simulation.observable_coefficients,
    )
    learned = learned_guide(
        simulation.basis,
        simulation.cache.U_half_numpy,
        simulation.cache.probability,
        simulation.cache.n_steps,
        1,
        superoperator.T,
        simulation.observable_coefficients,
    )
    assert np.allclose(learned.post_noise, equation.post_noise, atol=1e-10)
    assert conditional_variance_bound(0.25) == pytest.approx(0.0625)
    assert trajectory_variance_bound(np.array([0.1, 0.2])) == pytest.approx(0.05)


def test_pure_dephasing_projection_is_exact_on_an_incomplete_basis(tiny):
    config = tiny.updated(
        physics={
            "n_spins": 3,
            "J": 0.0,
            "hx": 0.0,
            "hz": 0.0,
            "final_time": 0.05,
            "observable_site_zero_based": 1,
        },
        learning={"feature_basis": "singles", "short_horizon": 0.05},
    )
    simulation = Simulation(config)
    rng = np.random.default_rng(8)
    angles = rng.random((1, 3)) * np.pi
    phi = rng.random((1, 3)) * 2 * np.pi
    from bogqt.physics import product_states_from_angles

    state = product_states_from_angles(angles, phi)[0]
    rho = np.outer(state, state.conj())
    evolved = apply_discrete_step(
        rho, simulation.cache.U_half_numpy, simulation.cache.probability, simulation.cache.z_numpy
    )
    superoperator = step_superoperator(
        simulation.basis, simulation.cache.U_half_numpy, simulation.cache.probability
    )
    assert np.allclose(
        simulation.basis.expectations_of_rho(evolved),
        superoperator.T @ simulation.basis.expectations_of_rho(rho),
        atol=1e-10,
    )


def test_sampled_mean_tracks_the_enumerated_distribution():
    config = _dephasing()
    simulation = Simulation(config)
    plus = simulation.cache.psi_from_numpy(plus_state(1))
    exact = enumerate_trajectories(simulation, plus, method="ordinary")
    sampled = run_trajectories(simulation, plus.repeat(4000, 1), method="ordinary", seed=123)
    assert abs(float(np.mean(sampled.observables)) - exact.mean_observable) < 0.05
    assert (
        abs(float(np.var(sampled.observables, ddof=1)) - exact.variance_observable)
        / exact.variance_observable
        < 0.25
    )


def test_nonfinite_guide_uses_the_original_branches(sim):
    branches = sim.cache.kraus_branches(sim.initial_psi(2), 0)

    def apply_guide(state):
        return torch.full_like(state, float("nan"))

    mixing = sim.config.mixing
    rotation = rotate_kraus(
        branches,
        apply_guide,
        degeneracy_tol=mixing.degeneracy_tol,
        probability_tol=mixing.probability_tol,
        eig_residual_tol=mixing.eig_residual_tol,
        hermiticity_tol=mixing.hermiticity_tol,
    )
    assert bool(rotation.fallback.all())
    assert torch.allclose(rotation.branches, branches)


def test_observable_feature_matches_the_quadratic_form(sim):
    psi = sim.initial_psi(2)
    direct = sim.observable(psi)
    component = sim.basis.expectations(psi)[:, sim.observable_index]
    assert torch.allclose(direct, component)
    value = expectation_value(sim.cache.observable_numpy, sim.cache.initial_density_numpy())
    assert float(direct[0]) == pytest.approx(value)
