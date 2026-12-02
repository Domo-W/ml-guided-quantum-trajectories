"""Experiment configuration.

The keys in ``configs/ising8.yaml`` that come from the implementation plan are
required. Additional study controls have defaults so the plan's example file
loads unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bogqt.errors import ConfigError

_PHYSICS_REQUIRED = (
    "n_spins",
    "boundary",
    "J",
    "hx",
    "hz",
    "gamma",
    "noise_convention",
    "initial_state",
    "observable",
    "observable_site_zero_based",
    "final_time",
)
_NUMERICS_REQUIRED = ("time_step", "splitting", "complex_dtype")
_LEARNING_REQUIRED = (
    "feature_basis",
    "max_starting_states",
    "short_runs_per_state",
    "validation_fraction_by_state",
    "short_horizon",
    "preparation_budget_seconds_per_primary_noise_setting",
)
_BENCHMARK_REQUIRED = (
    "target_absolute_rmse",
    "pilot_trajectories",
    "independent_batches",
    "device",
    "batch_size",
    "seed",
)

_METHOD_NAMES = (
    "ordinary",
    "local_observable",
    "equation_guide",
    "learned_guide",
    "control_variate",
    "predictor_alone",
)

_OPTIONAL: dict[str, dict[str, Any]] = {
    "physics": {},
    "numerics": {
        "real_dtype": "float64",
        "hamiltonian_propagator": "dense_expm",
        "time_steps_study": [0.02, 0.01, 0.005],
        "allow_reduced_precision": False,
        "allow_large_dense": False,
    },
    "reference": {
        "qutip_rtol": 1.0e-8,
        "qutip_atol": 1.0e-8,
        "qutip_nsteps": 100_000,
        "stability_tol": 0.002,
    },
    "learning": {
        "state_distribution": "product",
        "rollout_fraction": 0.0,
        "ridge_lambda": None,
        "ridge_lambdas": [1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0],
        "ridge_target": "full",
        "fix_identity_feature": True,
        "feature_scaling": "none",
        "horizon_check_states": 32,
        "horizon_runs_per_state": 4,
        "seed": None,
    },
    "benchmark": {
        "bias_allocation": 0.005,
        "noise_strengths": [0.05, 0.2, 1.0],
        "batch_sizes_sweep": [64, 256, 1024],
        "methods": list(_METHOD_NAMES),
        "control_variate_beta": 1.0,
        "control_variate_calibrate": False,
        "control_variate_guide": "learned",
        "calibration_pilot_trajectories": 256,
        "profile": True,
        "accuracy_reference": "continuous",
        "max_production_trajectories": 1_000_000,
        "min_production_trajectories": 32,
        "second_pilot_if_variance_vanishes": True,
    },
    "mixing": {
        "degeneracy_tol": 1.0e-12,
        "probability_tol": 1.0e-8,
        "eig_residual_tol": 1.0e-6,
        "hermiticity_tol": 1.0e-6,
    },
}


def _as_float_list(value: Any, name: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigError(f"{name} must be a non-empty list")
    return tuple(float(v) for v in value)


def _as_int_list(value: Any, name: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigError(f"{name} must be a non-empty list")
    return tuple(int(v) for v in value)


def _as_str_list(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigError(f"{name} must be a non-empty list")
    return tuple(str(v) for v in value)


def _section(raw: dict[str, Any], name: str, required: tuple[str, ...]) -> dict[str, Any]:
    if name not in raw:
        raise ConfigError(f"Missing config section '{name}'")
    section = raw[name]
    if not isinstance(section, dict):
        raise ConfigError(f"Config section '{name}' must be a mapping")
    known = set(required) | set(_OPTIONAL[name])
    unknown = sorted(set(section) - known)
    if unknown:
        raise ConfigError(f"Unknown {name} keys: {unknown}")
    missing = [key for key in required if key not in section]
    if missing:
        raise ConfigError(f"Missing {name} keys: {missing}")
    merged = dict(_OPTIONAL[name])
    merged.update(section)
    return merged


def _multiple(value: float, step: float, name: str) -> int:
    if step <= 0 or value <= 0:
        raise ConfigError(f"{name} and the time step must be positive")
    count = int(round(value / step))
    if count < 1 or abs(count * step - value) > 1e-8 * max(1.0, value):
        raise ConfigError(f"{name}={value} is not an integer multiple of time_step={step}")
    return count


@dataclass(frozen=True)
class PhysicsSpec:
    n_spins: int
    boundary: str
    J: float
    hx: float
    hz: float
    gamma: float
    noise_convention: str
    initial_state: str
    observable: str
    observable_site: int
    final_time: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_spins": self.n_spins,
            "boundary": self.boundary,
            "J": self.J,
            "hx": self.hx,
            "hz": self.hz,
            "gamma": self.gamma,
            "noise_convention": self.noise_convention,
            "initial_state": self.initial_state,
            "observable": self.observable,
            "observable_site_zero_based": self.observable_site,
            "final_time": self.final_time,
        }


@dataclass(frozen=True)
class NumericsSpec:
    time_step: float
    splitting: str
    complex_dtype: str
    real_dtype: str
    hamiltonian_propagator: str
    time_steps_study: tuple[float, ...]
    allow_reduced_precision: bool
    allow_large_dense: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_step": self.time_step,
            "splitting": self.splitting,
            "complex_dtype": self.complex_dtype,
            "real_dtype": self.real_dtype,
            "hamiltonian_propagator": self.hamiltonian_propagator,
            "time_steps_study": list(self.time_steps_study),
            "allow_reduced_precision": self.allow_reduced_precision,
            "allow_large_dense": self.allow_large_dense,
        }


@dataclass(frozen=True)
class ReferenceSpec:
    qutip_rtol: float
    qutip_atol: float
    qutip_nsteps: int
    stability_tol: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "qutip_rtol": self.qutip_rtol,
            "qutip_atol": self.qutip_atol,
            "qutip_nsteps": self.qutip_nsteps,
            "stability_tol": self.stability_tol,
        }


@dataclass(frozen=True)
class LearningSpec:
    feature_basis: str
    max_starting_states: int
    short_runs_per_state: int
    validation_fraction_by_state: float
    short_horizon: float
    preparation_budget_seconds: float
    state_distribution: str
    rollout_fraction: float
    ridge_lambda: float | None
    ridge_lambdas: tuple[float, ...]
    ridge_target: str
    fix_identity_feature: bool
    feature_scaling: str
    horizon_check_states: int
    horizon_runs_per_state: int
    seed: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_basis": self.feature_basis,
            "max_starting_states": self.max_starting_states,
            "short_runs_per_state": self.short_runs_per_state,
            "validation_fraction_by_state": self.validation_fraction_by_state,
            "short_horizon": self.short_horizon,
            "preparation_budget_seconds_per_primary_noise_setting": self.preparation_budget_seconds,
            "state_distribution": self.state_distribution,
            "rollout_fraction": self.rollout_fraction,
            "ridge_lambda": self.ridge_lambda,
            "ridge_lambdas": list(self.ridge_lambdas),
            "ridge_target": self.ridge_target,
            "fix_identity_feature": self.fix_identity_feature,
            "feature_scaling": self.feature_scaling,
            "horizon_check_states": self.horizon_check_states,
            "horizon_runs_per_state": self.horizon_runs_per_state,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class BenchmarkSpec:
    target_absolute_rmse: float
    pilot_trajectories: int
    independent_batches: int
    device: str
    batch_size: int
    seed: int
    bias_allocation: float
    noise_strengths: tuple[float, ...]
    batch_sizes_sweep: tuple[int, ...]
    methods: tuple[str, ...]
    control_variate_beta: float
    control_variate_calibrate: bool
    control_variate_guide: str
    calibration_pilot_trajectories: int
    profile: bool
    accuracy_reference: str
    max_production_trajectories: int
    min_production_trajectories: int
    second_pilot_if_variance_vanishes: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_absolute_rmse": self.target_absolute_rmse,
            "pilot_trajectories": self.pilot_trajectories,
            "independent_batches": self.independent_batches,
            "device": self.device,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "bias_allocation": self.bias_allocation,
            "noise_strengths": list(self.noise_strengths),
            "batch_sizes_sweep": list(self.batch_sizes_sweep),
            "methods": list(self.methods),
            "control_variate_beta": self.control_variate_beta,
            "control_variate_calibrate": self.control_variate_calibrate,
            "control_variate_guide": self.control_variate_guide,
            "calibration_pilot_trajectories": self.calibration_pilot_trajectories,
            "profile": self.profile,
            "accuracy_reference": self.accuracy_reference,
            "max_production_trajectories": self.max_production_trajectories,
            "min_production_trajectories": self.min_production_trajectories,
            "second_pilot_if_variance_vanishes": self.second_pilot_if_variance_vanishes,
        }


@dataclass(frozen=True)
class MixingSpec:
    degeneracy_tol: float
    probability_tol: float
    eig_residual_tol: float
    hermiticity_tol: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "degeneracy_tol": self.degeneracy_tol,
            "probability_tol": self.probability_tol,
            "eig_residual_tol": self.eig_residual_tol,
            "hermiticity_tol": self.hermiticity_tol,
        }


@dataclass(frozen=True)
class ExperimentConfig:
    physics: PhysicsSpec
    numerics: NumericsSpec
    reference: ReferenceSpec
    learning: LearningSpec
    benchmark: BenchmarkSpec
    mixing: MixingSpec

    @property
    def n_steps(self) -> int:
        return _multiple(self.physics.final_time, self.numerics.time_step, "final_time")

    @property
    def block_steps(self) -> int:
        return _multiple(self.learning.short_horizon, self.numerics.time_step, "short_horizon")

    @property
    def n_blocks(self) -> int:
        if self.n_steps % self.block_steps != 0:
            raise ConfigError("final_time is not an integer multiple of short_horizon")
        return self.n_steps // self.block_steps

    @property
    def torch_complex_dtype(self):
        import torch

        if self.numerics.complex_dtype == "complex128":
            return torch.complex128
        if self.numerics.complex_dtype == "complex64":
            return torch.complex64
        raise ConfigError(f"Unsupported complex dtype {self.numerics.complex_dtype}")

    @property
    def torch_real_dtype(self):
        import torch

        if self.numerics.real_dtype == "float64":
            return torch.float64
        if self.numerics.real_dtype == "float32":
            return torch.float32
        raise ConfigError(f"Unsupported real dtype {self.numerics.real_dtype}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "physics": self.physics.to_dict(),
            "numerics": self.numerics.to_dict(),
            "reference": self.reference.to_dict(),
            "learning": self.learning.to_dict(),
            "benchmark": self.benchmark.to_dict(),
            "mixing": self.mixing.to_dict(),
        }

    def updated(self, **sections: dict[str, Any]) -> ExperimentConfig:
        data = self.to_dict()
        for name, values in sections.items():
            if name not in data:
                raise ConfigError(f"Unknown config section '{name}'")
            data[name] = {**data[name], **values}
        return ExperimentConfig.from_dict(data)

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "physics": self.physics.to_dict(),
            "time_step": self.numerics.time_step,
            "splitting": self.numerics.splitting,
            "hamiltonian_propagator": self.numerics.hamiltonian_propagator,
            "complex_dtype": self.numerics.complex_dtype,
            "feature_basis": self.learning.feature_basis,
            "short_horizon": self.learning.short_horizon,
        }

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> ExperimentConfig:
        if not isinstance(raw, dict):
            raise ConfigError("Config root must be a mapping")
        unknown = sorted(set(raw) - set(_OPTIONAL))
        if unknown:
            raise ConfigError(f"Unknown config sections: {unknown}")
        physics_raw = _section(raw, "physics", _PHYSICS_REQUIRED)
        numerics_raw = _section(raw, "numerics", _NUMERICS_REQUIRED)
        reference_raw = _section({**raw, "reference": raw.get("reference", {})}, "reference", ())
        learning_raw = _section(raw, "learning", _LEARNING_REQUIRED)
        benchmark_raw = _section(raw, "benchmark", _BENCHMARK_REQUIRED)
        mixing_raw = _section({**raw, "mixing": raw.get("mixing", {})}, "mixing", ())
        cfg = ExperimentConfig(
            physics=_physics(physics_raw),
            numerics=_numerics(numerics_raw),
            reference=_reference(reference_raw),
            learning=_learning(learning_raw),
            benchmark=_benchmark(benchmark_raw),
            mixing=_mixing(mixing_raw),
        )
        _validate(cfg)
        return cfg

    @staticmethod
    def tiny() -> ExperimentConfig:
        """Small N=2 system used by the correctness tests."""
        return ExperimentConfig.from_dict(
            {
                "physics": {
                    "n_spins": 2,
                    "boundary": "open",
                    "J": 1.0,
                    "hx": 1.0,
                    "hz": 0.3,
                    "gamma": 0.2,
                    "noise_convention": "gamma_times_ZrhoZ_minus_rho",
                    "initial_state": "all_up_z",
                    "observable": "X",
                    "observable_site_zero_based": 0,
                    "final_time": 0.2,
                },
                "numerics": {
                    "time_step": 0.05,
                    "splitting": "symmetric_H_dephasing_H",
                    "complex_dtype": "complex128",
                },
                "learning": {
                    "feature_basis": "singles_and_nearest_pairs",
                    "max_starting_states": 8,
                    "short_runs_per_state": 2,
                    "validation_fraction_by_state": 0.25,
                    "short_horizon": 0.05,
                    "preparation_budget_seconds_per_primary_noise_setting": 1800,
                    "horizon_check_states": 2,
                    "horizon_runs_per_state": 2,
                },
                "benchmark": {
                    "target_absolute_rmse": 0.02,
                    "pilot_trajectories": 32,
                    "independent_batches": 2,
                    "device": "cpu",
                    "batch_size": 8,
                    "seed": 12345,
                    "min_production_trajectories": 4,
                },
            }
        )


def _physics(raw: dict[str, Any]) -> PhysicsSpec:
    return PhysicsSpec(
        n_spins=int(raw["n_spins"]),
        boundary=str(raw["boundary"]),
        J=float(raw["J"]),
        hx=float(raw["hx"]),
        hz=float(raw["hz"]),
        gamma=float(raw["gamma"]),
        noise_convention=str(raw["noise_convention"]),
        initial_state=str(raw["initial_state"]),
        observable=str(raw["observable"]),
        observable_site=int(raw["observable_site_zero_based"]),
        final_time=float(raw["final_time"]),
    )


def _numerics(raw: dict[str, Any]) -> NumericsSpec:
    return NumericsSpec(
        time_step=float(raw["time_step"]),
        splitting=str(raw["splitting"]),
        complex_dtype=str(raw["complex_dtype"]),
        real_dtype=str(raw["real_dtype"]),
        hamiltonian_propagator=str(raw["hamiltonian_propagator"]),
        time_steps_study=_as_float_list(raw["time_steps_study"], "numerics.time_steps_study"),
        allow_reduced_precision=bool(raw["allow_reduced_precision"]),
        allow_large_dense=bool(raw["allow_large_dense"]),
    )


def _reference(raw: dict[str, Any]) -> ReferenceSpec:
    return ReferenceSpec(
        qutip_rtol=float(raw["qutip_rtol"]),
        qutip_atol=float(raw["qutip_atol"]),
        qutip_nsteps=int(raw["qutip_nsteps"]),
        stability_tol=float(raw["stability_tol"]),
    )


def _learning(raw: dict[str, Any]) -> LearningSpec:
    ridge_lambda = raw["ridge_lambda"]
    return LearningSpec(
        feature_basis=str(raw["feature_basis"]),
        max_starting_states=int(raw["max_starting_states"]),
        short_runs_per_state=int(raw["short_runs_per_state"]),
        validation_fraction_by_state=float(raw["validation_fraction_by_state"]),
        short_horizon=float(raw["short_horizon"]),
        preparation_budget_seconds=float(
            raw["preparation_budget_seconds_per_primary_noise_setting"]
        ),
        state_distribution=str(raw["state_distribution"]),
        rollout_fraction=float(raw["rollout_fraction"]),
        ridge_lambda=None if ridge_lambda is None else float(ridge_lambda),
        ridge_lambdas=_as_float_list(raw["ridge_lambdas"], "learning.ridge_lambdas"),
        ridge_target=str(raw["ridge_target"]),
        fix_identity_feature=bool(raw["fix_identity_feature"]),
        feature_scaling=str(raw["feature_scaling"]),
        horizon_check_states=int(raw["horizon_check_states"]),
        horizon_runs_per_state=int(raw["horizon_runs_per_state"]),
        seed=None if raw["seed"] is None else int(raw["seed"]),
    )


def _benchmark(raw: dict[str, Any]) -> BenchmarkSpec:
    return BenchmarkSpec(
        target_absolute_rmse=float(raw["target_absolute_rmse"]),
        pilot_trajectories=int(raw["pilot_trajectories"]),
        independent_batches=int(raw["independent_batches"]),
        device=str(raw["device"]),
        batch_size=int(raw["batch_size"]),
        seed=int(raw["seed"]),
        bias_allocation=float(raw["bias_allocation"]),
        noise_strengths=_as_float_list(raw["noise_strengths"], "benchmark.noise_strengths"),
        batch_sizes_sweep=_as_int_list(raw["batch_sizes_sweep"], "benchmark.batch_sizes_sweep"),
        methods=_as_str_list(raw["methods"], "benchmark.methods"),
        control_variate_beta=float(raw["control_variate_beta"]),
        control_variate_calibrate=bool(raw["control_variate_calibrate"]),
        control_variate_guide=str(raw["control_variate_guide"]),
        calibration_pilot_trajectories=int(raw["calibration_pilot_trajectories"]),
        profile=bool(raw["profile"]),
        accuracy_reference=str(raw["accuracy_reference"]),
        max_production_trajectories=int(raw["max_production_trajectories"]),
        min_production_trajectories=int(raw["min_production_trajectories"]),
        second_pilot_if_variance_vanishes=bool(raw["second_pilot_if_variance_vanishes"]),
    )


def _mixing(raw: dict[str, Any]) -> MixingSpec:
    return MixingSpec(
        degeneracy_tol=float(raw["degeneracy_tol"]),
        probability_tol=float(raw["probability_tol"]),
        eig_residual_tol=float(raw["eig_residual_tol"]),
        hermiticity_tol=float(raw["hermiticity_tol"]),
    )


def _validate(cfg: ExperimentConfig) -> None:
    physics = cfg.physics
    if physics.boundary != "open":
        raise ConfigError("Only open boundaries are implemented")
    if physics.noise_convention != "gamma_times_ZrhoZ_minus_rho":
        raise ConfigError("Unsupported noise convention")
    if physics.initial_state != "all_up_z":
        raise ConfigError("Only the all-up Z initial state is implemented")
    if physics.observable not in {"X", "Y", "Z"}:
        raise ConfigError("Observable must be a single-site X, Y, or Z")
    if physics.n_spins < 1:
        raise ConfigError("n_spins must be positive")
    if physics.observable_site < 0 or physics.observable_site >= physics.n_spins:
        raise ConfigError("observable site is outside the chain")
    if physics.gamma < 0:
        raise ConfigError("gamma must be non-negative")
    limit = 12 if cfg.numerics.allow_large_dense else 10
    if physics.n_spins > limit:
        raise ConfigError(
            f"n_spins={physics.n_spins} is above the dense-propagator limit {limit}. "
            "The checked study is N<=8."
        )
    numerics = cfg.numerics
    if numerics.splitting != "symmetric_H_dephasing_H":
        raise ConfigError(
            "Only the symmetric Hamiltonian/dephasing/Hamiltonian splitting is implemented"
        )
    if numerics.hamiltonian_propagator not in {"dense_expm", "local_trotter"}:
        raise ConfigError("hamiltonian_propagator must be dense_expm or local_trotter")
    if numerics.complex_dtype not in {"complex128", "complex64"}:
        raise ConfigError("complex_dtype must be complex128 or complex64")
    if numerics.complex_dtype != "complex128" and not numerics.allow_reduced_precision:
        raise ConfigError("complex64 requires numerics.allow_reduced_precision: true")
    if numerics.real_dtype not in {"float64", "float32"}:
        raise ConfigError("real_dtype must be float64 or float32")
    learning = cfg.learning
    if learning.feature_basis not in {"singles", "singles_and_nearest_pairs"}:
        raise ConfigError("Unknown feature_basis")
    if not 0.0 < learning.validation_fraction_by_state < 1.0:
        raise ConfigError("validation fraction must be between 0 and 1")
    if learning.max_starting_states < 2:
        raise ConfigError("max_starting_states must be at least 2")
    if learning.short_runs_per_state < 1:
        raise ConfigError("short_runs_per_state must be positive")
    if not 0.0 <= learning.rollout_fraction <= 1.0:
        raise ConfigError("rollout_fraction must be in [0, 1]")
    if learning.state_distribution != "product":
        raise ConfigError("Only product-state training distributions are implemented")
    if learning.ridge_target not in {"full", "increment"}:
        raise ConfigError("ridge_target must be full or increment")
    if learning.feature_scaling not in {"none", "standardize"}:
        raise ConfigError("feature_scaling must be none or standardize")
    if any(value < 0 for value in learning.ridge_lambdas):
        raise ConfigError("ridge lambdas must be non-negative")
    benchmark = cfg.benchmark
    if benchmark.target_absolute_rmse <= 0:
        raise ConfigError("target_absolute_rmse must be positive")
    if benchmark.pilot_trajectories < 2 or benchmark.independent_batches < 1:
        raise ConfigError("pilot and batch counts are too small")
    if benchmark.batch_size < 1:
        raise ConfigError("batch_size must be positive")
    if benchmark.device not in {"cpu", "cuda"}:
        raise ConfigError("device must be cpu or cuda")
    unknown_methods = sorted(set(benchmark.methods) - set(_METHOD_NAMES))
    if unknown_methods:
        raise ConfigError(f"Unknown methods: {unknown_methods}")
    if benchmark.control_variate_guide not in {"learned", "equation"}:
        raise ConfigError("control_variate_guide must be learned or equation")
    if benchmark.accuracy_reference not in {"continuous", "discrete"}:
        raise ConfigError("accuracy_reference must be continuous or discrete")
    if benchmark.max_production_trajectories < 1:
        raise ConfigError("max_production_trajectories must be positive")
    # Derived timing relations raise ConfigError when the grid does not close.
    _ = cfg.n_steps
    _ = cfg.n_blocks


def load_config(path: str | Path) -> ExperimentConfig:
    file_path = Path(path)
    try:
        raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"Could not read {file_path}: {exc}") from exc
    if raw is None:
        raise ConfigError(f"{file_path} is empty")
    return ExperimentConfig.from_dict(raw)


def dump_config(config: ExperimentConfig, path: str | Path) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(
        yaml.safe_dump(config.to_dict(), sort_keys=False),
        encoding="utf-8",
    )
