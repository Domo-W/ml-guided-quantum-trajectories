import numpy as np
import pytest
from scipy.linalg import expm

from bogqt.control_variate import apply_control_variate, branch_increments, estimate_beta
from bogqt.errors import FingerprintMismatch
from bogqt.guides import GuideTables, step_superoperator
from bogqt.learning import (
    config_fingerprint,
    fit_dataset,
    generate_dataset,
    load_dataset,
    load_model,
    save_dataset,
    save_model,
)
from bogqt.physics import product_states_from_angles
from bogqt.regression import fit_propagation_matrix, propagate_features
from bogqt.trajectories import Simulation, enumerate_trajectories


def _trotter(tiny, dt, **physics):
    return tiny.updated(
        physics={"final_time": 0.2, **physics},
        numerics={"time_step": dt, "hamiltonian_propagator": "local_trotter"},
        learning={"short_horizon": dt},
    )


def test_local_gates_are_exact_for_a_single_hamiltonian_term(tiny):
    for physics in (
        {"J": 0.0, "hx": 0.0, "hz": 1.0},
        {"J": 0.0, "hx": 1.3, "hz": 0.0},
        {"J": 0.7, "hx": 0.0, "hz": 0.0},
    ):
        simulation = Simulation(_trotter(tiny, 0.05, **physics))
        exact = expm(-1j * simulation.cache.hamiltonian_numpy * (0.5 * 0.05))
        assert np.allclose(simulation.cache.U_half_numpy, exact, atol=1e-10)


def test_trotter_error_scales_as_a_second_order_step(tiny):
    errors = []
    for dt in (0.2, 0.1):
        simulation = Simulation(_trotter(tiny, dt))
        exact = expm(-1j * simulation.cache.hamiltonian_numpy * (0.5 * dt))
        errors.append(np.linalg.norm(simulation.cache.U_half_numpy - exact))
    ratio = errors[0] / errors[1]
    assert 5.0 < ratio < 12.0


def test_control_variate_has_zero_conditional_mean(tiny):
    config = tiny.updated(physics={"final_time": 0.05})
    simulation = Simulation(config)
    rng = np.random.default_rng(19)
    post = rng.normal(size=(1, simulation.cache.n_spins, simulation.basis.size))
    table = GuideTables(np.zeros((2, simulation.basis.size)), post, kind="learned")
    ensemble = enumerate_trajectories(
        simulation,
        simulation.initial_psi(1),
        method="control_variate",
        guides=table,
        beta=0.7,
    )
    assert ensemble.mean_correction == pytest.approx(0.0, abs=1e-9)
    assert ensemble.mean_controlled == pytest.approx(ensemble.mean_observable, abs=1e-9)
    observables = np.array([0.2, -0.1, 0.4, 0.0])
    corrections = np.array([1.0, 0.0, -1.0, 0.5])
    beta = estimate_beta(observables, corrections)
    assert beta == pytest.approx(
        np.cov(observables, corrections, ddof=1)[0, 1] / np.var(corrections, ddof=1)
    )
    adjusted = apply_control_variate(observables, corrections, 1.0)
    assert np.allclose(adjusted, observables - corrections)


def test_unnormalized_increment_matches_the_normalized_average():
    import torch

    probabilities = torch.tensor([[0.2, 0.8]], dtype=torch.float64)
    normalized = torch.tensor([[0.5, -0.25]], dtype=torch.float64)
    quadratic = normalized * probabilities
    increments = branch_increments(quadratic, probabilities)
    expected = normalized - torch.sum(probabilities * normalized, dim=-1, keepdim=True)
    assert torch.allclose(increments, expected)


def test_ridge_recovers_a_known_map_and_fixes_identity():
    rng = np.random.default_rng(3)
    width = 6
    samples = 40
    incoming = rng.normal(size=(samples, width))
    incoming[:, 0] = 1.0
    truth = rng.normal(scale=0.05, size=(width, width))
    truth[0, :] = 0.0
    truth[0, 0] = 1.0
    outgoing = incoming @ truth.T
    fitted = fit_propagation_matrix(incoming, outgoing, 0.0, fix_identity=True, increment=False)
    assert fitted[0, 0] == pytest.approx(1.0)
    assert np.allclose(fitted[0, 1:], 0.0)
    assert np.allclose(fitted, truth, atol=1e-8)
    increment = fit_propagation_matrix(incoming, outgoing, 0.0, fix_identity=True, increment=True)
    assert np.allclose(increment, truth, atol=1e-8)
    scale = np.linspace(1.0, 2.0, width)
    scaled = fit_propagation_matrix(
        incoming, outgoing, 0.0, fix_identity=True, increment=False, scale=scale
    )
    assert np.allclose(scaled, truth, atol=1e-8)
    rolled = propagate_features(truth, incoming[:2], 3)
    manual = incoming[:2]
    for _ in range(3):
        manual = manual @ truth.T
    assert np.allclose(rolled, manual)


def test_dataset_roundtrip_and_fingerprint(tmp_path, tiny):
    config = tiny.updated(
        physics={"gamma": 0.0, "final_time": 0.1},
        learning={
            "max_starting_states": 24,
            "short_runs_per_state": 1,
            "horizon_check_states": 2,
            "horizon_runs_per_state": 1,
            "ridge_lambda": 0.0,
            "validation_fraction_by_state": 0.25,
        },
    )
    simulation = Simulation(config)
    dataset = generate_dataset(simulation, seed=5)
    assert np.allclose(dataset["features_in"][:, 0], 1.0)
    rebuilt = product_states_from_angles(dataset["theta"], dataset["phi"])
    assert np.allclose(rebuilt, dataset["statevectors"])
    superoperator = step_superoperator(
        simulation.basis, simulation.cache.U_half_numpy, simulation.cache.probability
    )
    predicted = dataset["features_in"] @ superoperator
    assert np.allclose(predicted, dataset["features_out"], atol=1e-8)
    folder = save_dataset(tmp_path / "data", dataset, config)
    model = fit_dataset(simulation, load_dataset(folder))
    assert model["propagation_matrix"][0, 0] == pytest.approx(1.0)
    assert np.allclose(model["propagation_matrix"], superoperator.T, atol=1e-6)
    assert model["guide_post_noise"].shape[0] == simulation.cache.n_steps
    model_dir = save_model(tmp_path / "model", model, config)
    loaded = load_model(model_dir, config)
    assert loaded["meta"]["not_fit_on_production_batches"] is True
    shifted = config.updated(physics={"gamma": 0.4})
    with pytest.raises(FingerprintMismatch):
        load_model(model_dir, shifted)
    assert config_fingerprint(config) != config_fingerprint(shifted)
