"""Pilots, production replicates, and single-answer cost.

A statistical replicate is one estimator made from the production trajectory
count. ``batch_size`` is only the number of statevectors advanced together.
Preparation is charged in full to one answer; the 20 replicates are a study of
that answer, not a reason to divide preparation by 20. Reference solves are
study costs. They are not added to a method that does not need them to produce
its estimate.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from bogqt.config import ExperimentConfig, dump_config
from bogqt.control_variate import estimate_beta
from bogqt.cost import (
    approximate_linear_cost,
    jackknife_rmse,
    rmse,
    sample_variance,
    single_answer_cost,
    trajectories_for_target,
)
from bogqt.errors import BiasExceedsTarget
from bogqt.guides import GuideTables, equation_guide, local_observable_guide
from bogqt.learning import config_fingerprint, empty_basis_check, load_model
from bogqt.records import collect_environment, memory_snapshot, reset_peak_memory, save_json
from bogqt.reference import discrete_expectation, reference_pair
from bogqt.timing import synchronize
from bogqt.trajectories import Simulation, predict_from_coefficients, run_many

_LEARNED_METHODS = ("learned_guide", "predictor_alone")


def dry_run_plan(config: ExperimentConfig, methods: list[str] | None = None) -> dict[str, Any]:
    """Resolve the job without sampling, fitting, or calling the Lindblad solver."""
    chosen = list(config.benchmark.methods if methods is None else methods)
    simulation = Simulation(config)
    return {
        "dry_run": True,
        "fingerprint": config_fingerprint(config),
        "n_spins": config.physics.n_spins,
        "gamma": config.physics.gamma,
        "final_time": config.physics.final_time,
        "time_step": config.numerics.time_step,
        "n_steps": config.n_steps,
        "block_steps": config.block_steps,
        "dim": simulation.cache.dim,
        "feature_basis": config.learning.feature_basis,
        "feature_count": simulation.basis.size,
        "propagator": config.numerics.hamiltonian_propagator,
        "dtype": config.numerics.complex_dtype,
        "device": config.benchmark.device,
        "batch_size": config.benchmark.batch_size,
        "pilot_trajectories": config.benchmark.pilot_trajectories,
        "independent_batches": config.benchmark.independent_batches,
        "target_absolute_rmse": config.benchmark.target_absolute_rmse,
        "methods": chosen,
        "learned_methods_require_model": [
            name
            for name in chosen
            if name in _LEARNED_METHODS
            or name == "control_variate"
            and config.benchmark.control_variate_guide == "learned"
        ],
        "samples_executed": 0,
    }


def run_benchmark(
    config: ExperimentConfig,
    output: str | Path,
    *,
    methods: list[str] | None = None,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    dump_config(config, folder / "resolved_config.yaml")
    chosen = list(config.benchmark.methods if methods is None else methods)
    setup_started = time.perf_counter()
    simulation = Simulation(config)
    synchronize(simulation.device)
    operator_setup = time.perf_counter() - setup_started
    model = None
    if model_dir is not None:
        model = load_model(model_dir, config)
    elif any(_needs_learned_model(config, method) for method in chosen):
        raise FileNotFoundError(
            "This benchmark includes a learned guide. Pass the frozen model directory."
        )
    reference_started = time.perf_counter()
    references = _references(config, simulation)
    reference_seconds = time.perf_counter() - reference_started
    method_records = [
        _evaluate_method(
            simulation,
            method,
            model=model,
            references=references,
            operator_setup_seconds=operator_setup,
        )
        for method in chosen
    ]
    summary = {
        "fingerprint": config_fingerprint(config),
        "environment": collect_environment(),
        "config": config.to_dict(),
        "operator_setup_seconds": operator_setup,
        "reference_seconds": reference_seconds,
        "reference_seconds_are_study_costs": True,
        "references": references,
        "methods": method_records,
    }
    save_json(folder / "summary.json", summary)
    _write_summary_csv(folder / "summary.csv", method_records)
    return summary


def profile_batch_sizes(
    simulation: Simulation,
    *,
    sizes: list[int] | None = None,
    trajectories: int = 256,
    seed: int | None = None,
    method: str = "ordinary",
    guides: GuideTables | None = None,
) -> list[dict[str, float | int | str]]:
    """Warm up each batch size, then time a fixed trajectory count."""
    chosen = list(simulation.config.benchmark.batch_sizes_sweep if sizes is None else sizes)
    base_seed = simulation.config.benchmark.seed if seed is None else seed
    rows: list[dict[str, float | int | str]] = []
    for size in chosen:
        run_many(
            simulation,
            min(size, trajectories),
            method=method,
            batch_size=size,
            seed=base_seed,
            guides=guides,
        )
        reset_peak_memory(simulation.device)
        timed = run_many(
            simulation,
            trajectories,
            method=method,
            batch_size=size,
            seed=base_seed + size,
            guides=guides,
            profile=True,
        )
        rows.append(
            {
                "method": method,
                "batch_size": int(size),
                "trajectories": int(trajectories),
                "wall_seconds": timed.wall_seconds,
                "seconds_per_trajectory": timed.wall_seconds / trajectories,
                "trajectories_per_second": trajectories / timed.wall_seconds
                if timed.wall_seconds
                else 0.0,
                **{f"profile_{key}": value for key, value in timed.profile_seconds.items()},
                **memory_snapshot(simulation.device),
            }
        )
    return rows


def _needs_learned_model(config: ExperimentConfig, method: str) -> bool:
    if method in _LEARNED_METHODS:
        return True
    return method == "control_variate" and config.benchmark.control_variate_guide == "learned"


def _references(config: ExperimentConfig, simulation: Simulation) -> dict[str, Any]:
    discrete = discrete_expectation(simulation.cache)
    payload: dict[str, Any] = {"discrete": discrete}
    if config.benchmark.accuracy_reference == "continuous":
        pair = reference_pair(config, simulation.cache)
        payload.update(pair)
        payload["scoring_reference"] = pair["continuous"]
        payload["estimator_bias"] = pair["discrete"] - pair["continuous"]
    else:
        payload["scoring_reference"] = discrete
        payload["estimator_bias"] = 0.0
        payload["continuous"] = None
    return payload


def _guide_for_method(
    simulation: Simulation,
    method: str,
    model: dict[str, Any] | None,
) -> tuple[GuideTables | None, float, dict[str, Any]]:
    if method == "ordinary":
        return None, 0.0, {}
    if method == "local_observable":
        started = time.perf_counter()
        table = local_observable_guide(
            simulation.observable_coefficients,
            simulation.cache.n_steps,
            simulation.cache.n_spins,
        )
        return table, time.perf_counter() - started, {}
    if method == "equation_guide" or (
        method == "control_variate"
        and simulation.config.benchmark.control_variate_guide == "equation"
    ):
        started = time.perf_counter()
        table = equation_guide(
            simulation.basis,
            simulation.cache.U_half_numpy,
            simulation.cache.probability,
            simulation.cache.n_steps,
            simulation.observable_coefficients,
        )
        return table, time.perf_counter() - started, {"guide_source": "equation"}
    if model is None:
        raise FileNotFoundError(f"{method} needs a frozen learned model")
    empty_basis_check(simulation.basis, model["feature_names"])
    table = GuideTables(
        grid=np.asarray(model["guide_grid"], dtype=np.float64),
        post_noise=np.asarray(model["guide_post_noise"], dtype=np.float64),
        kind="learned",
    )
    return (
        table,
        0.0,
        {
            "guide_source": "learned",
            "training_preparation_seconds": float(model["meta"]["preparation_seconds"]),
        },
    )


def _evaluate_method(
    simulation: Simulation,
    method: str,
    *,
    model: dict[str, Any] | None,
    references: dict[str, Any],
    operator_setup_seconds: float,
) -> dict[str, Any]:
    config = simulation.config
    table, guide_seconds, guide_info = _guide_for_method(simulation, method, model)
    training_seconds = float(guide_info.get("training_preparation_seconds", 0.0))
    preparation = operator_setup_seconds + guide_seconds + training_seconds
    reference = float(references["scoring_reference"])
    bias = float(references["estimator_bias"])
    record: dict[str, Any] = {
        "method": method,
        "gamma": config.physics.gamma,
        "n_spins": config.physics.n_spins,
        "feature_size": simulation.basis.size,
        "device": str(simulation.device),
        "dtype": config.numerics.complex_dtype,
        "batch_size": config.benchmark.batch_size,
        "reference": reference,
        "reference_kind": config.benchmark.accuracy_reference,
        "discretization_bias": bias,
        "target_absolute_rmse": config.benchmark.target_absolute_rmse,
        "operator_setup_seconds": operator_setup_seconds,
        "guide_seconds": guide_seconds,
        **guide_info,
    }
    if method == "predictor_alone":
        return _predictor_record(simulation, table, record, preparation, reference)
    beta = config.benchmark.control_variate_beta
    if method == "control_variate" and config.benchmark.control_variate_calibrate:
        pilot = _run_labeled(
            simulation,
            method,
            table,
            config.benchmark.calibration_pilot_trajectories,
            config.benchmark.seed + 1000,
        )
        beta = estimate_beta(pilot.observables, pilot.corrections)
        preparation += pilot.wall_seconds
        record["calibration_pilot_seconds"] = pilot.wall_seconds
        record["beta_source"] = "independent_pilot"
    else:
        record["beta_source"] = "fixed"
    record["beta"] = beta
    pilot = _run_labeled(
        simulation,
        method,
        table,
        config.benchmark.pilot_trajectories,
        config.benchmark.seed + 2000,
    )
    preparation += pilot.wall_seconds
    values = pilot.controlled(beta) if method == "control_variate" else pilot.observables
    variance = sample_variance(values)
    record["pilot_seconds"] = pilot.wall_seconds
    record["pilot_variance"] = variance
    record["pilot_fallback_fraction"] = _fraction(pilot)
    if variance < 1e-18 and config.benchmark.second_pilot_if_variance_vanishes:
        second = _run_labeled(
            simulation,
            method,
            table,
            config.benchmark.pilot_trajectories,
            config.benchmark.seed + 3000,
        )
        preparation += second.wall_seconds
        second_values = (
            second.controlled(beta) if method == "control_variate" else second.observables
        )
        variance = max(variance, sample_variance(second_values))
        record["second_pilot_seconds"] = second.wall_seconds
        record["second_pilot_variance"] = sample_variance(second_values)
    try:
        production = trajectories_for_target(variance, bias, config.benchmark.target_absolute_rmse)
    except BiasExceedsTarget as exc:
        record.update(_failed(preparation, "bias_exceeds_target", str(exc)))
        return record
    confirmed_zero = variance < 1e-18
    if confirmed_zero:
        production = config.benchmark.min_production_trajectories
        record["variance_note"] = "near_zero_variance_confirmed_by_second_pilot"
    if production > config.benchmark.max_production_trajectories:
        record.update(
            _failed(
                preparation,
                "production_count_exceeds_cap",
                f"required {production} trajectories exceeds the cap",
            )
        )
        record["required_trajectories"] = production
        return record
    record["production_trajectories"] = production
    reset_peak_memory(simulation.device)
    warmup = _run_labeled(
        simulation,
        method,
        table,
        min(config.benchmark.batch_size, production),
        config.benchmark.seed + 4000,
        profile=False,
    )
    replicates = []
    estimates = []
    replicate_times = []
    for index in range(config.benchmark.independent_batches):
        result = _run_labeled(
            simulation,
            method,
            table,
            production,
            config.benchmark.seed + 5000 + index,
            profile=config.benchmark.profile and index == 0,
        )
        estimate = float(
            np.mean(result.controlled(beta) if method == "control_variate" else result.observables)
        )
        replicates.append(
            {
                "index": index,
                "seed": config.benchmark.seed + 5000 + index,
                "estimate": estimate,
                "wall_seconds": result.wall_seconds,
                "fallback_fraction": _fraction(result),
                "profile_seconds": result.profile_seconds,
            }
        )
        estimates.append(estimate)
        replicate_times.append(result.wall_seconds)
    estimate_array = np.asarray(estimates, dtype=np.float64)
    if estimate_array.size >= 2:
        error, error_se = jackknife_rmse(estimate_array, reference)
    else:
        error, error_se = rmse(estimate_array, reference), None
    cold_sampling = warmup.wall_seconds + replicate_times[0]
    steady = float(np.mean(replicate_times[1:])) if len(replicate_times) > 1 else replicate_times[0]
    tau = float(np.mean(replicate_times)) / production
    record.update(
        {
            "status": "reached_target"
            if error <= config.benchmark.target_absolute_rmse
            else "missed_target",
            "reached_target": error <= config.benchmark.target_absolute_rmse,
            "estimator": "monte_carlo",
            "rmse": error,
            "rmse_jackknife_se": error_se,
            "replicate_variance": sample_variance(estimate_array)
            if len(estimate_array) > 1
            else None,
            "batch_estimates": estimates,
            "replicates": replicates,
            "preparation_seconds": preparation,
            "warmup_seconds": warmup.wall_seconds,
            "sampling_seconds_all_replicates": float(np.sum(replicate_times)),
            "cold_start_sampling_seconds": cold_sampling,
            "steady_replicate_seconds": steady,
            "single_answer_seconds": single_answer_cost(preparation, cold_sampling),
            "steady_answer_seconds": single_answer_cost(preparation, steady),
            "seconds_per_trajectory": tau,
            "profile_seconds_first_replicate": replicates[0].get("profile_seconds"),
            "memory": memory_snapshot(simulation.device),
            "linear_cost_approximation": _linear_or_none(
                preparation, tau, variance, bias, config.benchmark.target_absolute_rmse
            ),
        }
    )
    return record


def _predictor_record(
    simulation: Simulation,
    table: GuideTables | None,
    record: dict[str, Any],
    preparation: float,
    reference: float,
) -> dict[str, Any]:
    if table is None:
        raise RuntimeError("predictor_alone requires guide coefficients")
    synchronize(simulation.device)
    started = time.perf_counter()
    prediction = float(
        predict_from_coefficients(simulation, table.grid[0], simulation.initial_psi(1))[0]
    )
    synchronize(simulation.device)
    sampling = time.perf_counter() - started
    error = abs(prediction - reference)
    target = simulation.config.benchmark.target_absolute_rmse
    record.update(
        {
            "status": "reached_target" if error <= target else "predictor_bias_misses_target",
            "reached_target": error <= target,
            "estimator": "deterministic_prediction",
            "prediction": prediction,
            "rmse": error,
            "rmse_jackknife_se": 0.0,
            "batch_estimates": [prediction],
            "preparation_seconds": preparation,
            "warmup_seconds": 0.0,
            "cold_start_sampling_seconds": sampling,
            "steady_replicate_seconds": sampling,
            "single_answer_seconds": single_answer_cost(preparation, sampling),
            "steady_answer_seconds": single_answer_cost(preparation, sampling),
            "sampling_seconds_all_replicates": sampling,
            "production_trajectories": 0,
            "note": "Model bias has no trajectory-count knob.",
            "memory": memory_snapshot(simulation.device),
        }
    )
    return record


def _run_labeled(simulation, method, table, total, seed, profile=False):
    # Control variate keeps the original Kraus probabilities and adds the correction.
    return run_many(
        simulation,
        total,
        method=method,
        batch_size=simulation.config.benchmark.batch_size,
        seed=seed,
        guides=table,
        profile=profile,
    )


def _fraction(result) -> float:
    if result.n_noise_updates == 0:
        return 0.0
    return result.n_fallback / result.n_noise_updates


def _failed(preparation: float, status: str, message: str) -> dict[str, Any]:
    return {
        "status": status,
        "reached_target": False,
        "preparation_seconds": preparation,
        "single_answer_seconds": preparation,
        "message": message,
        "sampling_seconds_all_replicates": 0.0,
    }


def _linear_or_none(preparation, tau, variance, bias, target):
    try:
        return approximate_linear_cost(preparation, tau, variance, bias, target)
    except BiasExceedsTarget:
        return None


def _write_summary_csv(path: Path, records: list[dict[str, Any]]) -> None:
    import pandas as pd

    columns = [
        "method",
        "status",
        "reached_target",
        "rmse",
        "reference",
        "preparation_seconds",
        "single_answer_seconds",
        "steady_answer_seconds",
        "production_trajectories",
        "pilot_variance",
    ]
    rows = [{key: record.get(key) for key in columns} for record in records]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
