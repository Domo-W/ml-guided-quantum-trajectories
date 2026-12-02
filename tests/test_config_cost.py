import math

import numpy as np
import pytest

from bogqt.config import ExperimentConfig, load_config
from bogqt.cost import (
    approximate_linear_cost,
    jackknife_rmse,
    sample_variance,
    single_answer_cost,
    trajectories_for_target,
)
from bogqt.errors import BiasExceedsTarget, ConfigError

PLAN_YAML = """
physics:
  n_spins: 8
  boundary: open
  J: 1.0
  hx: 1.0
  hz: 0.3
  gamma: 0.2
  noise_convention: gamma_times_ZrhoZ_minus_rho
  initial_state: all_up_z
  observable: X
  observable_site_zero_based: 3
  final_time: 2.0
numerics:
  time_step: 0.01
  splitting: symmetric_H_dephasing_H
  complex_dtype: complex128
learning:
  feature_basis: singles_and_nearest_pairs
  max_starting_states: 1000
  short_runs_per_state: 8
  validation_fraction_by_state: 0.2
  short_horizon: 0.01
  preparation_budget_seconds_per_primary_noise_setting: 1800
benchmark:
  target_absolute_rmse: 0.02
  pilot_trajectories: 256
  independent_batches: 20
  device: cpu
  batch_size: 256
  seed: 12345
"""


def test_plan_example_and_primary_config(tmp_path):
    example = tmp_path / "plan.yaml"
    example.write_text(PLAN_YAML, encoding="utf-8")
    loaded = load_config(example)
    primary = load_config("configs/ising8.yaml")
    assert loaded.n_steps == 200
    assert primary.n_steps == 200
    assert primary.physics.observable_site == 3
    assert primary.benchmark.independent_batches == 20
    assert load_config("configs/ising4.yaml").physics.n_spins == 4
    assert load_config("configs/ising6.yaml").physics.n_spins == 6


def test_unknown_key_and_bad_site_are_rejected():
    raw = ExperimentConfig.tiny().to_dict()
    raw["physics"]["not_a_parameter"] = 1
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict(raw)
    raw = ExperimentConfig.tiny().to_dict()
    raw["physics"]["observable_site_zero_based"] = 5
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict(raw)


def test_roundtrip_defaults():
    original = ExperimentConfig.tiny()
    restored = ExperimentConfig.from_dict(original.to_dict())
    assert restored == original


def test_sample_count_and_jackknife():
    assert trajectories_for_target(0.04, 0.0, 0.02) == 100
    with pytest.raises(BiasExceedsTarget):
        trajectories_for_target(0.01, 0.03, 0.02)
    estimates = np.array([0.0, 0.02, -0.01, 0.01])
    error, spread = jackknife_rmse(estimates, 0.0)
    assert error == pytest.approx(math.sqrt(np.mean(estimates**2)))
    assert spread > 0
    assert sample_variance([0.0, 2.0]) == pytest.approx(2.0)
    assert single_answer_cost(3.0, 1.5) == 4.5
    curve = approximate_linear_cost(3.0, 0.01, 0.04, 0.0, 0.02)
    assert curve["kind"] == "linear_approximation"
    assert curve["trajectories"] == 100
    assert curve["cost_seconds"] == pytest.approx(4.0)
