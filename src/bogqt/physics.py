"""Open Ising chain, all-up initial state, and product-state samples.

The Hamiltonian, with hbar = 1, is

    H = J sum_i Z_i Z_{i+1} + h_x sum_i X_i + h_z sum_i Z_i.

The computational-basis vector 0 is the +1 eigenstate of every Z.
"""

from __future__ import annotations

import numpy as np

from bogqt.features import embed_operator


def hamiltonian(
    n_spins: int, coupling: float, hx: float, hz: float, boundary: str = "open"
) -> np.ndarray:
    if boundary != "open":
        raise ValueError("Only open boundaries are implemented")
    dim = 1 << n_spins
    operator = np.zeros((dim, dim), dtype=np.complex128)
    for site in range(n_spins - 1):
        left = embed_operator(n_spins, site, "Z")
        right = embed_operator(n_spins, site + 1, "Z")
        operator += coupling * (left @ right)
    for site in range(n_spins):
        operator += hx * embed_operator(n_spins, site, "X")
        operator += hz * embed_operator(n_spins, site, "Z")
    return 0.5 * (operator + operator.conj().T)


def observable_operator(n_spins: int, letter: str, site: int) -> np.ndarray:
    return embed_operator(n_spins, site, letter)


def z_operators(n_spins: int) -> list[np.ndarray]:
    return [embed_operator(n_spins, site, "Z") for site in range(n_spins)]


def initial_statevector(n_spins: int) -> np.ndarray:
    state = np.zeros(1 << n_spins, dtype=np.complex128)
    state[0] = 1.0
    return state


def initial_density(n_spins: int) -> np.ndarray:
    density = np.zeros((1 << n_spins, 1 << n_spins), dtype=np.complex128)
    density[0, 0] = 1.0
    return density


def sample_haar_angles(
    n_states: int,
    n_spins: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Bloch angles of Haar-random pure product states. The |0> amplitude is real."""
    cosine = np.clip(1.0 - 2.0 * rng.random((n_states, n_spins)), -1.0, 1.0)
    theta = np.arccos(cosine)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=(n_states, n_spins))
    return theta, phi


def product_states_from_angles(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Return product states of shape (batch, 2**n) from Bloch angles of shape (batch, n)."""
    angles_theta = np.asarray(theta, dtype=np.float64)
    angles_phi = np.asarray(phi, dtype=np.float64)
    if angles_theta.shape != angles_phi.shape or angles_theta.ndim != 2:
        raise ValueError("theta and phi must have shape (batch, n_spins)")
    batch, n_spins = angles_theta.shape
    states = np.ones((batch, 1), dtype=np.complex128)
    for site in range(n_spins):
        zero = np.cos(angles_theta[:, site] / 2.0)
        one = np.exp(1j * angles_phi[:, site]) * np.sin(angles_theta[:, site] / 2.0)
        amplitudes = np.stack((zero, one), axis=-1)
        states = (states[:, :, None] * amplitudes[:, None, :]).reshape(batch, -1)
    return states
