"""Channel-preserving two-branch rotations.

For unnormalized branches Phi = [K0 psi, K1 psi] and a Hermitian guide G,

    A = Phi^H Phi
    B = Phi^H G Phi
    b = Tr(B) / Tr(A)
    C = B - b A

C is traceless and Hermitian. Its eigenbasis V and the fixed Hadamard

    H2 = 1/sqrt(2) [[1, 1], [1, -1]]

define U = V H2, which makes the diagonal of U^H C U vanish. The rotated
branches are Phi U and are sampled with their norm probabilities. That
rotation depends on the current state and on G, and it still implements the
original channel on that state. No outcome is dropped and renormalized, and
the physical probabilities are never replaced by a learned score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from bogqt.timing import Timer

# Keep this in float64. torch.tensor(2.0) is float32, and dividing by it
# would round 1/sqrt(2) enough to break the probability-sum check.
_HADAMARD = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64) / math.sqrt(2.0)


@dataclass
class RotationResult:
    branches: torch.Tensor
    probabilities: torch.Tensor
    degenerate: torch.Tensor
    fallback: torch.Tensor
    equalized_value: torch.Tensor


def branch_probabilities(branches: torch.Tensor) -> torch.Tensor:
    """Norm squared of each branch. ``branches`` has shape (batch, dim, 2)."""
    return branches.real.square().sum(dim=1) + branches.imag.square().sum(dim=1)


def mixture(branches: torch.Tensor) -> torch.Tensor:
    """Sum of unnormalized branch projectors, shape (batch, dim, dim)."""
    return torch.einsum("bir,bjr->bij", branches, branches.conj())


def _symmetrize(matrix: torch.Tensor) -> torch.Tensor:
    return 0.5 * (matrix + matrix.mH)


def rotate_kraus(
    branches: torch.Tensor,
    apply_guide,
    *,
    degeneracy_tol: float,
    probability_tol: float,
    eig_residual_tol: float,
    hermiticity_tol: float,
    timer: Timer | None = None,
) -> RotationResult:
    """Return rotated unnormalized branches. Bad rows keep the original Kraus map."""
    clock = timer or Timer(False, branches.device)
    batch = branches.shape[0]
    original_probabilities = branch_probabilities(branches)
    with clock.section("guide_eval"):
        guided = torch.stack(
            (apply_guide(branches[:, :, 0]), apply_guide(branches[:, :, 1])),
            dim=-1,
        )
    with clock.section("gram"):
        raw_a = torch.einsum("bdi,bdj->bij", branches.conj(), branches)
        raw_b = torch.einsum("bdi,bdj->bij", branches.conj(), guided)
        # Hermiticity is checked on the raw guide gram. Symmetrizing first would hide it.
        bad_hermitian = (raw_b - raw_b.mH).abs().sum(dim=(-2, -1)) > hermiticity_tol
        gram_a = _symmetrize(raw_a)
        gram_b = _symmetrize(raw_b)
        trace_a = torch.diagonal(gram_a, dim1=-2, dim2=-1).sum(dim=-1).real
        trace_b = torch.diagonal(gram_b, dim1=-2, dim2=-1).sum(dim=-1).real
        bad_mass = trace_a.abs() < 1e-14
        safe_trace = torch.where(bad_mass, torch.ones_like(trace_a), trace_a)
        equalized = trace_b / safe_trace
        centered = gram_b - equalized[:, None, None].to(gram_b.dtype) * gram_a
        centered = _symmetrize(centered)
        trace_c = torch.diagonal(centered, dim1=-2, dim2=-1).sum(dim=-1)
        bad_trace = trace_c.abs() > hermiticity_tol
        eye = torch.eye(2, dtype=centered.dtype, device=centered.device)
        centered = centered - (0.5 * trace_c)[:, None, None].to(centered.dtype) * eye
    with clock.section("rotate"):
        eigenvalues, eigenvectors = torch.linalg.eigh(centered)
        gap = (eigenvalues[:, 1] - eigenvalues[:, 0]).abs()
        degenerate = gap <= degeneracy_tol
        diagonal = torch.diag_embed(eigenvalues.to(centered.dtype))
        reconstructed = eigenvectors @ diagonal @ eigenvectors.mH
        residual = (reconstructed - centered).abs().sum(dim=(-2, -1))
        bad_eig = (~torch.isfinite(residual)) | (residual > eig_residual_tol)
        hadamard = _HADAMARD.to(device=centered.device, dtype=centered.dtype)
        unitary = eigenvectors @ hadamard
        identity = torch.eye(2, dtype=unitary.dtype, device=unitary.device).expand(batch, 2, 2)
        use_identity = (
            degenerate
            | bad_hermitian
            | bad_trace
            | bad_eig
            | bad_mass
            | (~torch.isfinite(equalized))
        )
        unitary = torch.where(use_identity[:, None, None], identity, unitary)
        rotated = torch.einsum("bdr,brs->bds", branches, unitary)
    probabilities = branch_probabilities(rotated)
    probability_sum = probabilities.sum(dim=-1)
    bad_probability = (
        (~torch.isfinite(probability_sum))
        | ((probability_sum - 1.0).abs() > probability_tol)
        | (probabilities < -1e-10).any(dim=-1)
        | (probabilities[:, 0] < -probability_tol)
        | (probabilities[:, 0] > 1.0 + probability_tol)
    )
    fallback = bad_hermitian | bad_trace | bad_eig | bad_mass | bad_probability
    rotated = torch.where(fallback[:, None, None], branches, rotated)
    probabilities = torch.where(fallback[:, None], original_probabilities, probabilities)
    tiny_negative = (probabilities < 0) & (probabilities > -1e-12)
    probabilities = torch.where(tiny_negative, torch.zeros_like(probabilities), probabilities)
    return RotationResult(
        branches=rotated,
        probabilities=probabilities,
        degenerate=degenerate & ~fallback,
        fallback=fallback,
        equalized_value=equalized.real,
    )


def normalized_guide_values(branches: torch.Tensor, apply_guide) -> torch.Tensor:
    """Real normalized guide expectations. Zero-probability branches are NaN."""
    probabilities = branch_probabilities(branches)
    guided = torch.stack(
        (apply_guide(branches[:, :, 0]), apply_guide(branches[:, :, 1])),
        dim=-1,
    )
    quadratic = torch.sum(branches.conj() * guided, dim=1).real
    values = quadratic / probabilities.clamp_min(1e-30)
    return torch.where(probabilities > 1e-18, values, torch.full_like(values, float("nan")))
