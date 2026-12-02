"""Batched trajectories. Ordinary, guided, oracle, and control-variate paths share one update."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from bogqt.channels import OperatorCache
from bogqt.config import ExperimentConfig
from bogqt.control_variate import apply_control_variate, branch_increments, quadratic_forms
from bogqt.features import FeatureBasis
from bogqt.guides import GuideTables
from bogqt.mixing import branch_probabilities, rotate_kraus
from bogqt.timing import Timer, synchronize

METHODS = (
    "ordinary",
    "local_observable",
    "equation_guide",
    "learned_guide",
    "oracle",
    "control_variate",
)
GUIDED_METHODS = ("local_observable", "equation_guide", "learned_guide", "oracle")


@dataclass
class TrajectoryRun:
    observables: np.ndarray
    corrections: np.ndarray
    n_noise_updates: int
    n_degenerate: int
    n_fallback: int
    profile_seconds: dict[str, float]
    wall_seconds: float
    final_states: np.ndarray | None = None

    @property
    def estimates(self) -> np.ndarray:
        return self.observables

    def controlled(self, beta: float) -> np.ndarray:
        return apply_control_variate(self.observables, self.corrections, beta)


@dataclass
class EnsembleResult:
    mean_observable: float
    mean_correction: float
    mean_controlled: float
    variance_observable: float
    probabilities_sum: float
    n_paths: int
    n_fallback_events: int
    final_density: np.ndarray


class Simulation:
    def __init__(self, config: ExperimentConfig, device: str | None = None) -> None:
        chosen = config.benchmark.device if device is None else device
        if chosen == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        self.config = config
        self.device = torch.device(chosen)
        self.cache = OperatorCache(config, self.device)
        self.basis = FeatureBasis(config.physics.n_spins, config.learning.feature_basis)
        self.observable_index = self.basis.single_index(
            config.physics.observable_site,
            config.physics.observable,
        )
        self.observable_coefficients = self.basis.observable_coefficients(
            config.physics.observable,
            config.physics.observable_site,
        )

    def initial_psi(self, batch: int) -> torch.Tensor:
        return self.cache.initial_psi(batch)

    def observable(self, psi: torch.Tensor) -> torch.Tensor:
        return self.basis.terms[self.observable_index].expectation(psi)


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    return generator


def _substeps(n_steps: int, n_spins: int) -> list[tuple[str, int, int]]:
    plan: list[tuple[str, int, int]] = []
    for step in range(n_steps):
        plan.append(("U", step, -1))
        for site in range(n_spins):
            plan.append(("N", step, site))
        plan.append(("U", step, -1))
    return plan


def _nonzero_rows(table: np.ndarray) -> list[tuple[int, ...]]:
    rows: list[tuple[int, ...]] = []
    for step in range(table.shape[0]):
        for site in range(table.shape[1]):
            rows.append(tuple(int(index) for index in np.flatnonzero(table[step, site])))
    return rows


class _GuideView:
    def __init__(
        self,
        simulation: Simulation,
        table: GuideTables | None,
        dense_posts: np.ndarray | None,
    ) -> None:
        self.simulation = simulation
        self.table = table
        self.coeffs: torch.Tensor | None = None
        self.indices: list[tuple[int, ...]] = []
        self.dense: torch.Tensor | None = None
        if dense_posts is not None:
            self.dense = torch.as_tensor(
                np.asarray(dense_posts),
                device=simulation.device,
                dtype=simulation.cache.dtype,
            )
        elif table is not None:
            self.coeffs = torch.as_tensor(
                np.asarray(table.post_noise, dtype=np.float64),
                device=simulation.device,
                dtype=simulation.config.torch_real_dtype,
            )
            self.indices = _nonzero_rows(table.post_noise)

    def apply(self, step: int, site: int, psi: torch.Tensor) -> torch.Tensor:
        if self.dense is not None:
            operator = self.dense[step, site]
            return torch.matmul(psi, operator.transpose(0, 1))
        if self.coeffs is None:
            raise RuntimeError("This method needs a guide, but none was provided")
        flat = step * self.simulation.cache.n_spins + site
        return self.simulation.basis.apply_operator(
            self.coeffs[step, site], psi, self.indices[flat]
        )


def _prepare_noise(
    simulation: Simulation,
    psi: torch.Tensor,
    step: int,
    site: int,
    method: str,
    guides: _GuideView | None,
    timer: Timer,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    branches = simulation.cache.kraus_branches(psi, site)
    probabilities = branch_probabilities(branches)
    zeros = torch.zeros(psi.shape[0], dtype=torch.bool, device=psi.device)
    if method == "ordinary":
        return branches, probabilities, None, zeros, zeros
    if guides is None:
        raise RuntimeError(f"{method} requires a guide")

    def apply_guide(state: torch.Tensor) -> torch.Tensor:
        return guides.apply(step, site, state)

    if method == "control_variate":
        with timer.section("guide_eval"):
            guided = torch.stack(
                (apply_guide(branches[:, :, 0]), apply_guide(branches[:, :, 1])),
                dim=-1,
            )
        quadratic = quadratic_forms(branches, guided)
        increments = branch_increments(quadratic, probabilities)
        return branches, probabilities, increments, zeros, zeros
    if method not in GUIDED_METHODS:
        raise ValueError(f"Unknown method '{method}'")
    mixing = simulation.config.mixing
    rotation = rotate_kraus(
        branches,
        apply_guide,
        degeneracy_tol=mixing.degeneracy_tol,
        probability_tol=mixing.probability_tol,
        eig_residual_tol=mixing.eig_residual_tol,
        hermiticity_tol=mixing.hermiticity_tol,
        timer=timer,
    )
    return (
        rotation.branches,
        rotation.probabilities,
        None,
        rotation.degenerate,
        rotation.fallback,
    )


def _normalize(
    branches: torch.Tensor, probabilities: torch.Tensor, chosen: torch.Tensor
) -> torch.Tensor:
    batch, dim, _ = branches.shape
    weight = probabilities.gather(1, chosen.view(batch, 1)).squeeze(1)
    # A nonpositive chosen weight means the draw missed both masses. Move only
    # those rows to the other branch. This is not a renormalization.
    alternate = 1 - chosen
    chosen = torch.where(weight <= 0, alternate, chosen)
    weight = probabilities.gather(1, chosen.view(batch, 1)).squeeze(1)
    gather_index = chosen.view(batch, 1, 1).expand(batch, dim, 1)
    selected = branches.gather(2, gather_index).squeeze(2)
    scale = torch.sqrt(weight.clamp_min(1e-30)).unsqueeze(-1)
    return selected / scale


def _sample_indices(probabilities: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    draws = torch.rand(
        probabilities.shape[0],
        generator=generator,
        device=generator.device,
        dtype=probabilities.dtype,
    )
    if draws.device != probabilities.device:
        draws = draws.to(probabilities.device)
    # Branch 0 is kept when the draw falls below its norm probability.
    # The complement is branch 1. The two probabilities are not renormalized.
    return (draws >= probabilities[:, 0]).to(torch.long)


@torch.no_grad()
def run_trajectories(
    simulation: Simulation,
    psi: torch.Tensor,
    *,
    method: str,
    n_steps: int | None = None,
    guides: GuideTables | None = None,
    dense_posts: np.ndarray | None = None,
    seed: int | None = None,
    generator: torch.Generator | None = None,
    profile: bool = False,
    return_states: bool = False,
) -> TrajectoryRun:
    """Evolve a batch of statevectors. ``psi`` has shape (batch, dim)."""
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'")
    if psi.ndim != 2:
        raise ValueError("psi must have shape (batch, dim)")
    steps = simulation.cache.n_steps if n_steps is None else n_steps
    if generator is None:
        if seed is None:
            raise ValueError("run_trajectories needs a seed or a generator")
        generator = make_generator(seed, simulation.device)
    timer = Timer(profile, simulation.device)
    view = None if method == "ordinary" else _GuideView(simulation, guides, dense_posts)
    state = psi
    corrections = torch.zeros(
        psi.shape[0], device=psi.device, dtype=simulation.config.torch_real_dtype
    )
    n_degenerate = torch.zeros((), device=psi.device, dtype=torch.long)
    n_fallback = torch.zeros((), device=psi.device, dtype=torch.long)
    synchronize(simulation.device)
    started = time.perf_counter()
    for kind, step, site in _substeps(steps, simulation.cache.n_spins):
        if kind == "U":
            with timer.section("propagate"):
                state = simulation.cache.apply_half(state)
            continue
        branches, probabilities, increments, degenerate, fallback = _prepare_noise(
            simulation, state, step, site, method, view, timer
        )
        with timer.section("sample"):
            chosen = _sample_indices(probabilities, generator)
            state = _normalize(branches, probabilities, chosen)
            if increments is not None:
                corrections = corrections + increments.gather(1, chosen.view(-1, 1)).squeeze(1)
        n_degenerate = n_degenerate + degenerate.sum()
        n_fallback = n_fallback + fallback.sum()
    observables = simulation.observable(state)
    synchronize(simulation.device)
    wall = time.perf_counter() - started
    updates = int(psi.shape[0] * steps * simulation.cache.n_spins)
    return TrajectoryRun(
        observables=observables.detach().cpu().numpy().astype(np.float64),
        corrections=corrections.detach().cpu().numpy().astype(np.float64),
        n_noise_updates=updates,
        n_degenerate=int(n_degenerate.item()),
        n_fallback=int(n_fallback.item()),
        profile_seconds=timer.as_dict(),
        wall_seconds=wall,
        final_states=None
        if not return_states
        else state.detach().cpu().numpy().astype(np.complex128),
    )


@torch.no_grad()
def enumerate_trajectories(
    simulation: Simulation,
    psi0: torch.Tensor,
    *,
    method: str,
    n_steps: int | None = None,
    guides: GuideTables | None = None,
    dense_posts: np.ndarray | None = None,
    beta: float = 1.0,
    max_paths: int = 4096,
) -> EnsembleResult:
    """Exact probability-weighted ensemble for a tiny branch tree."""
    if psi0.ndim == 1:
        psi0 = psi0.reshape(1, -1)
    if psi0.shape[0] != 1:
        raise ValueError("enumerate_trajectories follows one initial state")
    steps = simulation.cache.n_steps if n_steps is None else n_steps
    n_noise = steps * simulation.cache.n_spins
    if n_noise > 20 or 2**n_noise > max_paths:
        raise ValueError(
            f"Refusing to enumerate 2^{n_noise} paths. Use a shorter tree or sample instead."
        )
    plan = _substeps(steps, simulation.cache.n_spins)
    view = None if method == "ordinary" else _GuideView(simulation, guides, dense_posts)
    timer = Timer(False, simulation.device)
    total_probability = 0.0
    mean_observable = 0.0
    mean_correction = 0.0
    second_moment = 0.0
    n_paths = 0
    n_fallback_events = 0
    density = np.zeros((simulation.cache.dim, simulation.cache.dim), dtype=np.complex128)

    def walk(
        state: torch.Tensor, probability: float, cursor: int, correction: float, fallbacks: int
    ) -> None:
        nonlocal total_probability, mean_observable, mean_correction, second_moment
        nonlocal n_paths, n_fallback_events
        if cursor == len(plan):
            value = float(simulation.observable(state)[0].detach().cpu())
            total_probability += probability
            mean_observable += probability * value
            mean_correction += probability * correction
            second_moment += probability * value * value
            n_paths += 1
            n_fallback_events += fallbacks
            vector = state[0].detach().cpu().numpy()
            density[:] += probability * np.outer(vector, np.conjugate(vector))
            return
        kind, step, site = plan[cursor]
        if kind == "U":
            walk(simulation.cache.apply_half(state), probability, cursor + 1, correction, fallbacks)
            return
        branches, probabilities, increments, _degenerate, fallback = _prepare_noise(
            simulation, state, step, site, method, view, timer
        )
        fell = fallbacks + int(bool(fallback[0].item()))
        for branch in (0, 1):
            weight = float(probabilities[0, branch].detach().cpu())
            if weight <= 1e-18:
                continue
            chosen = torch.tensor([branch], device=state.device, dtype=torch.long)
            nxt = _normalize(branches, probabilities, chosen)
            jump = 0.0 if increments is None else float(increments[0, branch].detach().cpu())
            walk(nxt, probability * weight, cursor + 1, correction + jump, fell)

    walk(psi0, 1.0, 0, 0.0, 0)
    variance = second_moment - mean_observable**2
    return EnsembleResult(
        mean_observable=mean_observable,
        mean_correction=mean_correction,
        mean_controlled=mean_observable - beta * mean_correction,
        variance_observable=max(0.0, variance),
        probabilities_sum=total_probability,
        n_paths=n_paths,
        n_fallback_events=n_fallback_events,
        final_density=density,
    )


def run_many(
    simulation: Simulation,
    total: int,
    *,
    method: str,
    batch_size: int,
    seed: int,
    n_steps: int | None = None,
    guides: GuideTables | None = None,
    dense_posts: np.ndarray | None = None,
    initial_states: np.ndarray | None = None,
    profile: bool = False,
) -> TrajectoryRun:
    """Run ``total`` trajectories in device batches that share one random stream."""
    if total < 1:
        raise ValueError("total must be positive")
    if initial_states is not None and len(initial_states) != total:
        raise ValueError("initial_states must contain one state per trajectory")
    generator = make_generator(seed, simulation.device)
    observables: list[np.ndarray] = []
    corrections: list[np.ndarray] = []
    n_updates = 0
    n_degenerate = 0
    n_fallback = 0
    profile_seconds: dict[str, float] = {}
    wall = 0.0
    offset = 0
    while offset < total:
        count = min(batch_size, total - offset)
        if initial_states is None:
            psi = simulation.initial_psi(count)
        else:
            psi = simulation.cache.psi_from_numpy(initial_states[offset : offset + count])
        result = run_trajectories(
            simulation,
            psi,
            method=method,
            n_steps=n_steps,
            guides=guides,
            dense_posts=dense_posts,
            generator=generator,
            profile=profile,
        )
        observables.append(result.observables)
        corrections.append(result.corrections)
        n_updates += result.n_noise_updates
        n_degenerate += result.n_degenerate
        n_fallback += result.n_fallback
        wall += result.wall_seconds
        for key, value in result.profile_seconds.items():
            profile_seconds[key] = profile_seconds.get(key, 0.0) + value
        offset += count
    return TrajectoryRun(
        observables=np.concatenate(observables),
        corrections=np.concatenate(corrections),
        n_noise_updates=n_updates,
        n_degenerate=n_degenerate,
        n_fallback=n_fallback,
        profile_seconds=profile_seconds,
        wall_seconds=wall,
    )


def predict_from_coefficients(
    simulation: Simulation, coefficients: np.ndarray, psi: torch.Tensor
) -> np.ndarray:
    features = simulation.basis.expectations(psi)
    weight = torch.as_tensor(
        np.asarray(coefficients, dtype=np.float64), device=psi.device, dtype=features.dtype
    )
    return (features * weight).sum(dim=-1).detach().cpu().numpy().astype(np.float64)
