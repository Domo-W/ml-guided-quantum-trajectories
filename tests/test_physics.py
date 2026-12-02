import numpy as np
import pytest
import torch
from scipy.linalg import expm

from bogqt.channels import dephasing_probability
from bogqt.features import PAULI_MATRICES, feature_count, kron_all
from bogqt.physics import hamiltonian
from bogqt.trajectories import Simulation


def test_feature_counts_and_pauli_matches_kron(sim):
    assert feature_count(8, "singles") == 25
    assert feature_count(8, "singles_and_nearest_pairs") == 88
    assert sim.basis.size == 16
    for term in sim.basis.terms:
        factors = [PAULI_MATRICES[letter] for letter in term.letters]
        dense = term.dense()
        assert np.allclose(dense, kron_all(factors))
        assert np.allclose(dense, dense.conj().T)
        eye = torch.eye(sim.cache.dim, dtype=torch.complex128)
        applied = term.apply(eye).detach().cpu().numpy().T
        assert np.allclose(applied, dense)
    overlaps = np.array(
        [
            [np.trace(left.dense() @ right.dense()) / sim.cache.dim for right in sim.basis.terms]
            for left in sim.basis.terms
        ]
    )
    assert np.allclose(overlaps, np.eye(sim.basis.size))


def test_open_ising_entries_and_all_up_expectations(sim):
    operator = hamiltonian(2, 1.0, 1.0, 0.3)
    assert operator[0, 0] == pytest.approx(1.0 + 2.0 * 0.3)
    assert operator[1, 1] == pytest.approx(-1.0)
    assert operator[0, 1] == pytest.approx(1.0)
    assert operator[0, 2] == pytest.approx(1.0)
    assert operator[0, 3] == pytest.approx(0.0)
    psi = sim.initial_psi(1)
    features = sim.basis.expectations(psi).detach().cpu().numpy()[0]
    assert features[0] == pytest.approx(1.0)
    assert features[sim.basis.single_index(0, "Z")] == pytest.approx(1.0)
    assert features[sim.basis.single_index(1, "Z")] == pytest.approx(1.0)
    assert features[sim.observable_index] == pytest.approx(0.0)
    assert np.allclose(sim.cache.hamiltonian_numpy, operator)


def test_half_step_matches_expm_and_preserves_norm(sim):
    unitary = expm(-1j * sim.cache.hamiltonian_numpy * (0.5 * sim.config.numerics.time_step))
    assert np.allclose(sim.cache.U_half_numpy, unitary)
    psi = torch.as_tensor(np.array([[0.3 + 0.1j, 0.2, -0.4j, 0.5]]), dtype=torch.complex128)
    psi = psi / torch.linalg.vector_norm(psi, dim=-1, keepdim=True)
    evolved = sim.cache.apply_half(psi)
    expected_norm = torch.ones(1, dtype=torch.float64)
    assert torch.allclose(torch.linalg.vector_norm(evolved, dim=-1), expected_norm, atol=1e-12)
    probability = dephasing_probability(0.2, 0.05)
    assert probability == pytest.approx((1.0 + np.exp(-2.0 * 0.2 * 0.05)) / 2.0)


def test_zero_noise_is_the_full_unitary(tiny):
    quiet = tiny.updated(physics={"gamma": 0.0})
    simulation = Simulation(quiet)
    final = expm(-1j * simulation.cache.hamiltonian_numpy * quiet.physics.final_time)
    psi = simulation.initial_psi(3)
    from bogqt.trajectories import run_trajectories

    result = run_trajectories(simulation, psi, method="ordinary", seed=7, return_states=True)
    expected = final[:, 0]
    assert result.final_states is not None
    assert np.allclose(result.final_states, expected, atol=1e-10)
    assert np.allclose(result.observables, result.observables[0])
    assert np.max(np.abs(result.observables)) <= 1.0 + 1e-10
