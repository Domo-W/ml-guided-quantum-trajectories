"""Pauli feature maps.

Site 0 is the most-significant factor in the Kronecker product, matching
``numpy.kron`` and QuTiP ``tensor``. A Pauli string is applied with bit flips
and phases. Y on a site is ``i X Z`` applied as Z, then X, then a factor of i.
Real coefficients of these strings are Hermitian, so expectations are real.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

PAULI_MATRICES: dict[str, np.ndarray] = {
    "I": np.eye(2, dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}


def feature_count(n_spins: int, kind: str) -> int:
    if kind == "singles":
        return 1 + 3 * n_spins
    if kind == "singles_and_nearest_pairs":
        return 1 + 3 * n_spins + 9 * (n_spins - 1)
    raise ValueError(f"Unknown feature basis '{kind}'")


def kron_all(operators: Sequence[np.ndarray]) -> np.ndarray:
    out = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for operator in operators:
        out = np.kron(out, operator)
    return out


def embed_operator(n_spins: int, site: int, letter: str) -> np.ndarray:
    if site < 0 or site >= n_spins:
        raise ValueError("site is outside the chain")
    factors = [PAULI_MATRICES["I"] for _ in range(n_spins)]
    factors[site] = PAULI_MATRICES[letter]
    return kron_all(factors)


def _bit_parity(values: np.ndarray) -> np.ndarray:
    bits = values.astype(np.uint64, copy=True)
    parity = np.zeros(values.shape, dtype=np.uint8)
    while bool(bits.any()):
        parity ^= (bits & np.uint64(1)).astype(np.uint8)
        bits >>= np.uint64(1)
    return parity


class PauliTerm:
    """One Hermitian Pauli string stored as masks plus a precomputed phase."""

    def __init__(self, n_spins: int, letters: tuple[str, ...], name: str) -> None:
        if len(letters) != n_spins:
            raise ValueError("Pauli string length must equal n_spins")
        self.n_spins = n_spins
        self.letters = letters
        self.name = name
        self.dim = 1 << n_spins
        xmask = 0
        zmask = 0
        phase = 1.0 + 0.0j
        for site, letter in enumerate(letters):
            shift = n_spins - 1 - site
            if letter == "I":
                continue
            if letter == "X":
                xmask |= 1 << shift
            elif letter == "Z":
                zmask |= 1 << shift
            elif letter == "Y":
                xmask |= 1 << shift
                zmask |= 1 << shift
                phase *= 1j
            else:
                raise ValueError(f"Unknown Pauli letter '{letter}'")
        self.xmask = xmask
        self.zmask = zmask
        basis = np.arange(self.dim, dtype=np.int64)
        signs = np.where(_bit_parity(basis & np.int64(zmask)) == 0, 1.0, -1.0)
        self.phase_on_basis = (signs * phase).astype(np.complex128)
        self.src_index = basis ^ np.int64(xmask)
        self.phase_out = self.phase_on_basis[self.src_index]
        self._dense: np.ndarray | None = None
        self._torch: dict[tuple[str, int | None, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def dense(self) -> np.ndarray:
        if self._dense is None:
            matrix = np.zeros((self.dim, self.dim), dtype=np.complex128)
            columns = np.arange(self.dim)
            matrix[columns ^ self.xmask, columns] = self.phase_on_basis
            self._dense = matrix
        return self._dense

    def _buffers(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (device.type, device.index, str(dtype))
        cached = self._torch.get(key)
        if cached is None:
            src = torch.as_tensor(self.src_index, device=device, dtype=torch.long)
            phase = torch.as_tensor(self.phase_out, device=device, dtype=dtype)
            cached = (src, phase)
            self._torch[key] = cached
        return cached

    def apply(self, psi: torch.Tensor) -> torch.Tensor:
        """Apply this Pauli to a batch of row statevectors with shape (batch, dim)."""
        src, phase = self._buffers(psi.device, psi.dtype)
        return psi.index_select(-1, src) * phase

    def expectation(self, psi: torch.Tensor) -> torch.Tensor:
        applied = self.apply(psi)
        return torch.sum(psi.conj() * applied, dim=-1).real


class FeatureBasis:
    def __init__(self, n_spins: int, kind: str) -> None:
        if kind not in {"singles", "singles_and_nearest_pairs"}:
            raise ValueError(f"Unknown feature basis '{kind}'")
        self.n_spins = n_spins
        self.kind = kind
        self.dim = 1 << n_spins
        self.terms = _build_terms(n_spins, kind)
        self.names = tuple(term.name for term in self.terms)
        self._index = {name: index for index, name in enumerate(self.names)}
        if len(self._index) != len(self.names):
            raise RuntimeError("Pauli feature names are not unique")
        if len(self.terms) != feature_count(n_spins, kind):
            raise RuntimeError("Feature count does not match the basis construction")

    @property
    def size(self) -> int:
        return len(self.terms)

    def single_index(self, site: int, letter: str) -> int:
        return self._index[f"{letter}{site}"]

    def expectations(self, psi: torch.Tensor) -> torch.Tensor:
        columns = [term.expectation(psi) for term in self.terms]
        return torch.stack(columns, dim=-1)

    def apply_operator(
        self,
        coeffs: torch.Tensor,
        psi: torch.Tensor,
        indices: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Apply ``sum_j coeffs[j] P_j`` without leaving the device."""
        chosen = range(self.size) if indices is None else indices
        accumulated: torch.Tensor | None = None
        for index in chosen:
            term = coeffs[index].to(dtype=psi.dtype) * self.terms[index].apply(psi)
            accumulated = term if accumulated is None else accumulated + term
        if accumulated is None:
            return torch.zeros_like(psi)
        return accumulated

    def conjugation_signs(self, site: int) -> np.ndarray:
        """Signs of ``Z_site P Z_site``. X or Y on ``site`` contributes a minus."""
        bit = 1 << (self.n_spins - 1 - site)
        signs = np.ones(self.size, dtype=np.float64)
        for index, term in enumerate(self.terms):
            if term.xmask & bit:
                signs[index] = -1.0
        return signs

    def coefficients_of_dense(self, matrix: np.ndarray) -> np.ndarray:
        """Real Pauli coefficients ``Tr(P_j M) / dim``. ``M`` must be Hermitian."""
        coeffs = np.empty(self.size, dtype=np.float64)
        imag_peak = 0.0
        for index, term in enumerate(self.terms):
            trace = np.trace(term.dense().conj().T @ matrix)
            imag_peak = max(imag_peak, abs(float(trace.imag)))
            coeffs[index] = float(trace.real) / self.dim
        if imag_peak > 1e-6:
            raise RuntimeError(f"Pauli coefficient has imaginary part {imag_peak}")
        return coeffs

    def operator_from_coefficients(self, coeffs: np.ndarray) -> np.ndarray:
        matrix = np.zeros((self.dim, self.dim), dtype=np.complex128)
        for weight, term in zip(np.asarray(coeffs, dtype=np.float64), self.terms, strict=True):
            if weight != 0.0:
                matrix += weight * term.dense()
        return matrix

    def expectations_of_rho(self, rho: np.ndarray) -> np.ndarray:
        values = np.empty(self.size, dtype=np.float64)
        for index, term in enumerate(self.terms):
            values[index] = float(np.trace(term.dense() @ rho).real)
        return values

    def observable_coefficients(self, letter: str, site: int) -> np.ndarray:
        coeffs = np.zeros(self.size, dtype=np.float64)
        coeffs[self.single_index(site, letter)] = 1.0
        return coeffs


def _build_terms(n_spins: int, kind: str) -> list[PauliTerm]:
    terms = [PauliTerm(n_spins, tuple("I" for _ in range(n_spins)), "I")]
    for site in range(n_spins):
        for letter in "XYZ":
            letters = ["I"] * n_spins
            letters[site] = letter
            terms.append(PauliTerm(n_spins, tuple(letters), f"{letter}{site}"))
    if kind == "singles_and_nearest_pairs":
        for site in range(n_spins - 1):
            for left in "XYZ":
                for right in "XYZ":
                    letters = ["I"] * n_spins
                    letters[site] = left
                    letters[site + 1] = right
                    terms.append(
                        PauliTerm(n_spins, tuple(letters), f"{left}{site}{right}{site + 1}")
                    )
    return terms
