"""Short ordinary trajectories, a ridge propagation model, and a frozen guide.

All short runs that start from one state stay in the same train or validation
split. Production replicates are not an input to this module. Horizon error is
measured on validation states only and is not the lambda-selection score.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from bogqt.config import ExperimentConfig, dump_config
from bogqt.errors import FingerprintMismatch
from bogqt.features import FeatureBasis
from bogqt.guides import coefficient_growth, learned_guide
from bogqt.physics import product_states_from_angles, sample_haar_angles
from bogqt.records import load_json, save_json
from bogqt.regression import (
    feature_rmse,
    fit_propagation_matrix,
    observable_mae,
    select_lambda,
    training_scale,
)
from bogqt.trajectories import Simulation, run_trajectories


def config_fingerprint(config: ExperimentConfig) -> str:
    payload = json.dumps(config.fingerprint_payload(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def generate_dataset(
    simulation: Simulation,
    *,
    n_states: int | None = None,
    seed: int | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    """Average ``short_runs_per_state`` ordinary branches over one model horizon."""
    config = simulation.config
    count = config.learning.max_starting_states if n_states is None else n_states
    base_seed = config.benchmark.seed if seed is None else seed
    if config.learning.seed is not None and seed is None:
        base_seed = config.learning.seed
    started = time.perf_counter()
    theta, phi, states, rollout = _starting_states(simulation, count, base_seed)
    features_in = _features_of(simulation, states)
    accumulator = np.zeros_like(features_in)
    runs = config.learning.short_runs_per_state
    block = config.block_steps
    iterator = range(runs)
    if progress:
        from tqdm import tqdm

        iterator = tqdm(iterator, desc="short runs")
    for run_index in iterator:
        result = run_trajectories(
            simulation,
            simulation.cache.psi_from_numpy(states),
            method="ordinary",
            n_steps=block,
            seed=base_seed + 2 + run_index,
            return_states=True,
        )
        assert result.final_states is not None
        accumulator += _features_of(simulation, result.final_states)
    features_out = accumulator / runs
    split = _split(count, config.learning.validation_fraction_by_state, base_seed)
    elapsed = time.perf_counter() - started
    return {
        "statevectors": states,
        "theta": theta,
        "phi": phi,
        "is_rollout": rollout,
        "features_in": features_in,
        "features_out": features_out,
        "split": split,
        "feature_names": np.array(simulation.basis.names),
        "meta": {
            "fingerprint": config_fingerprint(config),
            "seed": base_seed,
            "n_states": count,
            "short_runs_per_state": runs,
            "block_steps": block,
            "elapsed_seconds": elapsed,
            "state_distribution": config.learning.state_distribution,
            "rollout_fraction": config.learning.rollout_fraction,
            "feature_basis": config.learning.feature_basis,
        },
    }


def fit_dataset(simulation: Simulation, dataset: dict[str, Any]) -> dict[str, Any]:
    """Select ridge, freeze M, and precompute learned backward coefficients."""
    _check_fingerprint(simulation.config, dataset["meta"]["fingerprint"])
    started = time.perf_counter()
    config = simulation.config
    incoming = np.asarray(dataset["features_in"], dtype=np.float64)
    outgoing = np.asarray(dataset["features_out"], dtype=np.float64)
    split = np.asarray(dataset["split"])
    train = split == 0
    valid = split == 1
    scale = (
        training_scale(incoming[train])
        if config.learning.feature_scaling == "standardize"
        else None
    )
    increment = config.learning.ridge_target == "increment"
    if config.learning.ridge_lambda is None:
        selected = select_lambda(
            incoming[train],
            outgoing[train],
            incoming[valid],
            outgoing[valid],
            config.learning.ridge_lambdas,
            fix_identity=config.learning.fix_identity_feature,
            increment=increment,
            scale=scale,
        )
        propagation = np.asarray(selected["propagation_matrix"], dtype=np.float64)
        chosen = float(selected["lambda"])
        candidates = selected["candidates"]
    else:
        chosen = float(config.learning.ridge_lambda)
        propagation = fit_propagation_matrix(
            incoming[train],
            outgoing[train],
            chosen,
            fix_identity=config.learning.fix_identity_feature,
            increment=increment,
            scale=scale,
        )
        candidates = []
    tables = learned_guide(
        simulation.basis,
        simulation.cache.U_half_numpy,
        simulation.cache.probability,
        simulation.cache.n_steps,
        config.block_steps,
        propagation,
        simulation.observable_coefficients,
    )
    horizon = _horizon_metric(simulation, dataset, propagation)
    elapsed = time.perf_counter() - started
    data_elapsed = float(dataset["meta"].get("elapsed_seconds", 0.0))
    preparation = data_elapsed + elapsed
    growth = coefficient_growth(tables.grid)
    return {
        "propagation_matrix": propagation,
        "guide_grid": tables.grid,
        "guide_post_noise": tables.post_noise,
        "feature_names": np.array(simulation.basis.names),
        "meta": {
            "fingerprint": config_fingerprint(config),
            "lambda": chosen,
            "ridge_target": config.learning.ridge_target,
            "fix_identity_feature": config.learning.fix_identity_feature,
            "feature_scaling": config.learning.feature_scaling,
            "selection_metric": "one_step_feature_rmse",
            "candidates": candidates,
            "train_one_step_rmse": feature_rmse(propagation, incoming[train], outgoing[train]),
            "validation_one_step_rmse": feature_rmse(propagation, incoming[valid], outgoing[valid]),
            "horizon": horizon,
            "coefficient_growth": growth,
            "fit_seconds": elapsed,
            "data_seconds": data_elapsed,
            "preparation_seconds": preparation,
            "within_preparation_budget": preparation <= config.learning.preparation_budget_seconds,
            "preparation_budget_seconds": config.learning.preparation_budget_seconds,
            "identity_row_fixed": bool(config.learning.fix_identity_feature),
            "not_fit_on_production_batches": True,
        },
    }


def save_dataset(directory: str | Path, dataset: dict[str, Any], config: ExperimentConfig) -> Path:
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "dataset.npz",
        statevectors=dataset["statevectors"],
        theta=dataset["theta"],
        phi=dataset["phi"],
        is_rollout=dataset["is_rollout"],
        features_in=dataset["features_in"],
        features_out=dataset["features_out"],
        split=dataset["split"],
        feature_names=dataset["feature_names"],
    )
    save_json(folder / "dataset.json", dataset["meta"])
    dump_config(config, folder / "resolved_config.yaml")
    return folder


def load_dataset(directory: str | Path) -> dict[str, Any]:
    folder = Path(directory)
    with np.load(folder / "dataset.npz", allow_pickle=False) as stored:
        dataset = {key: stored[key] for key in stored.files}
    dataset["meta"] = load_json(folder / "dataset.json")
    return dataset


def save_model(directory: str | Path, model: dict[str, Any], config: ExperimentConfig) -> Path:
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "model.npz",
        propagation_matrix=model["propagation_matrix"],
        guide_grid=model["guide_grid"],
        guide_post_noise=model["guide_post_noise"],
        feature_names=model["feature_names"],
    )
    save_json(folder / "model.json", model["meta"])
    dump_config(config, folder / "resolved_config.yaml")
    return folder


def load_model(directory: str | Path, config: ExperimentConfig | None = None) -> dict[str, Any]:
    folder = Path(directory)
    with np.load(folder / "model.npz", allow_pickle=False) as stored:
        model = {key: stored[key] for key in stored.files}
    model["meta"] = load_json(folder / "model.json")
    if config is not None:
        _check_fingerprint(config, model["meta"]["fingerprint"])
    return model


def _starting_states(
    simulation: Simulation,
    count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    theta, phi = sample_haar_angles(count, simulation.cache.n_spins, rng)
    states = product_states_from_angles(theta, phi)
    rollout = np.zeros(count, dtype=bool)
    fraction = simulation.config.learning.rollout_fraction
    n_roll = int(round(fraction * count))
    if n_roll <= 0:
        return theta, phi, states, rollout
    roll_rng = np.random.default_rng(seed + 7919)
    chosen = np.arange(count - n_roll, count)
    horizons = roll_rng.integers(1, simulation.cache.n_steps + 1, size=n_roll)
    for horizon in np.unique(horizons):
        local = chosen[horizons == horizon]
        result = run_trajectories(
            simulation,
            simulation.cache.psi_from_numpy(states[local]),
            method="ordinary",
            n_steps=int(horizon),
            seed=seed + 8000 + int(horizon),
            return_states=True,
        )
        assert result.final_states is not None
        states[local] = result.final_states
        rollout[local] = True
    return theta, phi, states, rollout


def _features_of(simulation: Simulation, states: np.ndarray) -> np.ndarray:
    psi = simulation.cache.psi_from_numpy(states)
    return simulation.basis.expectations(psi).detach().cpu().numpy().astype(np.float64)


def _split(count: int, fraction: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 17)
    order = rng.permutation(count)
    n_valid = int(round(fraction * count))
    n_valid = min(max(1, n_valid), count - 1)
    split = np.zeros(count, dtype=np.int8)
    split[order[:n_valid]] = 1
    return split


def _horizon_metric(
    simulation: Simulation, dataset: dict[str, Any], propagation: np.ndarray
) -> dict[str, Any]:
    requested = simulation.config.learning.horizon_check_states
    if requested <= 0:
        return {"checked_states": 0}
    valid = np.flatnonzero(np.asarray(dataset["split"]) == 1)
    chosen = valid[:requested]
    if chosen.size == 0:
        return {"checked_states": 0}
    runs = simulation.config.learning.horizon_runs_per_state
    states = np.asarray(dataset["statevectors"])[chosen]
    totals = np.zeros(chosen.size, dtype=np.float64)
    for run_index in range(runs):
        result = run_trajectories(
            simulation,
            simulation.cache.psi_from_numpy(states),
            method="ordinary",
            seed=90_000 + run_index,
        )
        totals += result.observables
    labels = totals / runs
    features = np.asarray(dataset["features_in"], dtype=np.float64)[chosen]
    score = observable_mae(
        propagation,
        features,
        labels,
        simulation.observable_index,
        simulation.config.n_blocks,
    )
    return {
        "checked_states": int(chosen.size),
        "runs_per_state": runs,
        "source": "validation_split",
        "observable_mae": score,
    }


def _check_fingerprint(config: ExperimentConfig, fingerprint: str) -> None:
    actual = config_fingerprint(config)
    if actual != fingerprint:
        raise FingerprintMismatch(
            f"Frozen object fingerprint {fingerprint} does not match this config ({actual})"
        )


def empty_basis_check(basis: FeatureBasis, names: np.ndarray) -> None:
    stored = tuple(str(name) for name in names.tolist())
    if stored != basis.names:
        raise FingerprintMismatch("Feature names in the frozen file do not match this basis")
