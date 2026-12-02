"""Discrete symmetric channel shared by trajectories and density-matrix references.

One step is a Hamiltonian half step, an exact local dephasing channel on each
site from 0 to N-1, and a second Hamiltonian half step. For a dephasing
interval dt the Kraus operators on site i are

    p = (1 + exp(-2 gamma dt)) / 2
    K0 = sqrt(p) I
    K1 = sqrt(1 - p) Z_i

The half-step unitary is either exp(-i H dt/2) or the symmetric local-gate
product that approximates it. Both are materialized so the density-matrix
reference and the Pauli adjoint use the same operator the statevector applies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import expm

from bogqt.config import ExperimentConfig
from bogqt.physics import (
    hamiltonian,
    initial_density,
    initial_statevector,
    observable_operator,
    z_operators,
)


def dephasing_probability(gamma: float, dt: float) -> float:
    if gamma < 0 or dt < 0:
        raise ValueError("gamma and dt must be non-negative")
    return float((1.0 + math.exp(-2.0 * gamma * dt)) / 2.0)


def apply_unitary_rho(rho: np.ndarray, unitary: np.ndarray) -> np.ndarray:
    return unitary @ rho @ unitary.conj().T


def apply_dephasing_rho(rho: np.ndarray, z_matrix: np.ndarray, probability: float) -> np.ndarray:
    return probability * rho + (1.0 - probability) * (z_matrix @ rho @ z_matrix)


def apply_discrete_step(
    rho: np.ndarray,
    unitary: np.ndarray,
    probability: float,
    z_matrices: list[np.ndarray],
) -> np.ndarray:
    state = apply_unitary_rho(rho, unitary)
    for z_matrix in z_matrices:
        state = apply_dephasing_rho(state, z_matrix, probability)
    return apply_unitary_rho(state, unitary)


def propagate_density(
    rho: np.ndarray,
    unitary: np.ndarray,
    probability: float,
    z_matrices: list[np.ndarray],
    n_steps: int,
) -> np.ndarray:
    state = rho
    for _ in range(n_steps):
        state = apply_discrete_step(state, unitary, probability, z_matrices)
    return state


def expectation_value(operator: np.ndarray, rho: np.ndarray) -> float:
    return float(np.trace(operator @ rho).real)


@dataclass
class TrotterTables:
    """Diagonal phases and X-rotation angles for one symmetric half step of duration tau."""

    phase_z: torch.Tensor
    phase_even: torch.Tensor
    phase_odd_half: torch.Tensor
    phase_odd_full: torch.Tensor
    x_sources: tuple[torch.Tensor, ...]
    theta_z_applied_as_phase: bool
    theta_x: float


def _bond_parity(index: np.ndarray, n_spins: int, site: int) -> np.ndarray:
    left = (index >> (n_spins - 1 - site)) & 1
    right = (index >> (n_spins - 2 - site)) & 1
    return left ^ right


class OperatorCache:
    def __init__(self, config: ExperimentConfig, device: torch.device | str) -> None:
        self.config = config
        self.device = torch.device(device)
        self.dtype = config.torch_complex_dtype
        self.real_dtype = config.torch_real_dtype
        self.n_spins = config.physics.n_spins
        self.dim = 1 << self.n_spins
        self.n_steps = config.n_steps
        self.dt = config.numerics.time_step
        self.gamma = config.physics.gamma
        self.propagator = config.numerics.hamiltonian_propagator
        self.probability = dephasing_probability(self.gamma, self.dt)
        self.sqrt_p0 = math.sqrt(self.probability)
        self.sqrt_p1 = math.sqrt(max(0.0, 1.0 - self.probability))
        self.hamiltonian_numpy = hamiltonian(
            self.n_spins,
            config.physics.J,
            config.physics.hx,
            config.physics.hz,
            config.physics.boundary,
        )
        self.observable_numpy = observable_operator(
            self.n_spins,
            config.physics.observable,
            config.physics.observable_site,
        )
        self.z_numpy = z_operators(self.n_spins)
        self.z_signs = self._z_sign_table()
        self.x_sources = self._x_source_table()
        self.trotter = self._trotter_tables()
        self.U_half_numpy = self._build_half_numpy()
        self.U_half = torch.as_tensor(self.U_half_numpy, device=self.device, dtype=self.dtype)

    def _z_sign_table(self) -> torch.Tensor:
        signs = np.empty((self.n_spins, self.dim), dtype=np.float64)
        index = np.arange(self.dim)
        for site in range(self.n_spins):
            bit = (index >> (self.n_spins - 1 - site)) & 1
            signs[site] = np.where(bit == 0, 1.0, -1.0)
        return torch.as_tensor(signs, device=self.device, dtype=self.real_dtype)

    def _x_source_table(self) -> tuple[torch.Tensor, ...]:
        sources = []
        index = np.arange(self.dim, dtype=np.int64)
        for site in range(self.n_spins):
            src = index ^ np.int64(1 << (self.n_spins - 1 - site))
            sources.append(torch.as_tensor(src, device=self.device, dtype=torch.long))
        return tuple(sources)

    def _trotter_tables(self) -> TrotterTables:
        tau = 0.5 * self.dt
        physics = self.config.physics
        index = np.arange(self.dim)

        def z_product(idx: np.ndarray) -> np.ndarray:
            eigenvalue = np.zeros(idx.shape, dtype=np.float64)
            for site in range(self.n_spins):
                bit = (idx >> (self.n_spins - 1 - site)) & 1
                eigenvalue += np.where(bit == 0, 1.0, -1.0)
            return eigenvalue

        phase_z = np.exp(-1j * physics.hz * tau / 2.0 * z_product(index)).astype(np.complex128)
        phase_even = np.ones(self.dim, dtype=np.complex128)
        phase_odd_half = np.ones(self.dim, dtype=np.complex128)
        phase_odd_full = np.ones(self.dim, dtype=np.complex128)
        for site in range(0, self.n_spins - 1, 2):
            odd = _bond_parity(index, self.n_spins, site).astype(bool)
            eigenvalue = np.where(odd, -1.0, 1.0)
            phase_even *= np.exp(-1j * physics.J * tau / 2.0 * eigenvalue)
        for site in range(1, self.n_spins - 1, 2):
            odd = _bond_parity(index, self.n_spins, site).astype(bool)
            eigenvalue = np.where(odd, -1.0, 1.0)
            phase_odd_half *= np.exp(-1j * physics.J * tau / 2.0 * eigenvalue)
            phase_odd_full *= np.exp(-1j * physics.J * tau * eigenvalue)
        return TrotterTables(
            phase_z=torch.as_tensor(phase_even * 0 + phase_z, device=self.device, dtype=self.dtype),
            phase_even=torch.as_tensor(phase_even, device=self.device, dtype=self.dtype),
            phase_odd_half=torch.as_tensor(phase_odd_half, device=self.device, dtype=self.dtype),
            phase_odd_full=torch.as_tensor(phase_odd_full, device=self.device, dtype=self.dtype),
            x_sources=self.x_sources,
            theta_z_applied_as_phase=True,
            theta_x=float(physics.hx * tau / 2.0),
        )

    def _apply_rx(self, psi: torch.Tensor, theta: float) -> torch.Tensor:
        if theta == 0.0:
            return psi
        cosine = math.cos(theta)
        sine = math.sin(theta)
        out = psi
        for source in self.x_sources:
            flipped = out.index_select(-1, source)
            out = cosine * out - 1j * sine * flipped
        return out

    def apply_trotter_half(self, psi: torch.Tensor) -> torch.Tensor:
        """Symmetric product approximating exp(-i H dt/2). Rightmost factor acts first."""
        tables = self.trotter
        out = psi * tables.phase_z
        out = self._apply_rx(out, tables.theta_x)
        out = out * tables.phase_even
        out = out * tables.phase_odd_full
        out = out * tables.phase_even
        out = self._apply_rx(out, tables.theta_x)
        return out * tables.phase_z

    def apply_half(self, psi: torch.Tensor) -> torch.Tensor:
        if self.propagator == "local_trotter":
            return self.apply_trotter_half(psi)
        return torch.matmul(psi, self.U_half.transpose(0, 1))

    def _build_half_numpy(self) -> np.ndarray:
        if self.propagator == "dense_expm":
            return np.asarray(
                expm(-1j * self.hamiltonian_numpy * (0.5 * self.dt)), dtype=np.complex128
            )
        eye = torch.eye(self.dim, device=self.device, dtype=self.dtype)
        images = self.apply_trotter_half(eye)
        # Row i of ``images`` is (U |i>)^T, so the columns of the transpose are U's columns.
        return images.transpose(0, 1).detach().cpu().numpy().astype(np.complex128)

    def kraus_branches(self, psi: torch.Tensor, site: int) -> torch.Tensor:
        """Unnormalized branches with shape (batch, dim, 2)."""
        branch0 = self.sqrt_p0 * psi
        branch1 = self.sqrt_p1 * (psi * self.z_signs[site])
        return torch.stack((branch0, branch1), dim=-1)

    def initial_psi(self, batch: int) -> torch.Tensor:
        psi = torch.zeros((batch, self.dim), device=self.device, dtype=self.dtype)
        psi[:, 0] = 1
        return psi

    def psi_from_numpy(self, states: np.ndarray) -> torch.Tensor:
        array = np.asarray(states, dtype=np.complex128)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.shape[-1] != self.dim:
            raise ValueError("Statevector dimension does not match this system")
        return torch.as_tensor(array, device=self.device, dtype=self.dtype)

    def initial_density_numpy(self) -> np.ndarray:
        return initial_density(self.n_spins)

    def initial_state_numpy(self) -> np.ndarray:
        return initial_statevector(self.n_spins)
