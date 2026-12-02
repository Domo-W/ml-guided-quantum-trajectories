import numpy as np
import pytest

from bogqt.checks import oracle_check
from bogqt.cli import main
from bogqt.plotting import plot_results
from bogqt.reference import continuous_expectation, discrete_expectation, solver_stability
from bogqt.trajectories import Simulation


def test_oracle_check_on_the_tiny_chain(tiny):
    report = oracle_check(tiny.updated(physics={"final_time": 0.1}))
    assert report["passed"] is True


def test_qutip_uses_the_same_operators_and_tracks_a_fine_step():
    pytest.importorskip("qutip")
    import qutip as qt

    from bogqt.config import ExperimentConfig
    from bogqt.physics import hamiltonian

    def system(n_spins, dt, final_time, gamma):
        return ExperimentConfig.tiny().updated(
            physics={
                "n_spins": n_spins,
                "J": 1.0 if n_spins > 1 else 0.0,
                "hx": 1.0,
                "hz": 0.3,
                "gamma": gamma,
                "final_time": final_time,
                "observable_site_zero_based": 0,
            },
            numerics={"time_step": dt},
            learning={"short_horizon": dt, "feature_basis": "singles"},
        )

    closed = system(2, 0.05, 0.3, 0.0)
    simulation = Simulation(closed)
    eye = qt.qeye(2)
    sx = qt.sigmax()
    sz = qt.sigmaz()

    def embed(site, operator):
        factors = [eye, eye]
        factors[site] = operator
        return qt.tensor(factors)

    qutip_h = (
        embed(0, sz) * embed(1, sz)
        + embed(0, sx)
        + embed(1, sx)
        + 0.3 * embed(0, sz)
        + 0.3 * embed(1, sz)
    )
    assert np.allclose(simulation.cache.hamiltonian_numpy, hamiltonian(2, 1.0, 1.0, 0.3))
    assert np.allclose(simulation.cache.hamiltonian_numpy, qutip_h.full())
    assert discrete_expectation(simulation.cache) == pytest.approx(
        continuous_expectation(closed, simulation.cache), abs=1e-6
    )

    fine = Simulation(system(1, 0.001, 0.5, 0.2))
    coarse = Simulation(system(1, 0.05, 0.5, 0.2))
    reference = continuous_expectation(fine.config, fine.cache)
    fine_error = abs(discrete_expectation(fine.cache) - reference)
    coarse_error = abs(discrete_expectation(coarse.cache) - reference)
    assert fine_error < coarse_error
    assert fine_error < 1e-3
    stability = solver_stability(fine.config, fine.cache)
    assert stability["stable"]


def test_dry_run_does_not_sample(capsys):
    code = main(["benchmark", "--config", "configs/ising8.yaml", "--dry-run"])
    assert code == 0
    output = capsys.readouterr().out
    assert '"dry_run": true' in output
    assert '"n_steps": 200' in output
    assert '"feature_count": 88' in output
    assert '"samples_executed": 0' in output


def test_plot_writes_the_main_figures(tmp_path):
    records = [
        {
            "method": "ordinary",
            "rmse": 0.01,
            "single_answer_seconds": 2.0,
            "preparation_seconds": 0.5,
            "cold_start_sampling_seconds": 1.5,
            "reached_target": True,
            "target_absolute_rmse": 0.02,
            "feature_size": 25,
            "pilot_variance": 0.1,
            "memory": {"rss_bytes": 2_000_000},
        },
        {
            "method": "learned_guide",
            "rmse": 0.03,
            "single_answer_seconds": 4.0,
            "preparation_seconds": 3.0,
            "cold_start_sampling_seconds": 1.0,
            "reached_target": False,
            "target_absolute_rmse": 0.02,
            "feature_size": 88,
            "pilot_variance": 0.02,
            "memory": {"rss_bytes": 4_000_000},
        },
    ]
    written = plot_results(records, tmp_path)
    assert "error_vs_time.png" in written
    assert "cost_breakdown.png" in written
    assert "variance_vs_feature_size.png" in written
    assert (tmp_path / "error_vs_time.png").stat().st_size > 0


def test_unknown_config_flag_returns_exit_code_2(tmp_path):
    broken = tmp_path / "broken.yaml"
    broken.write_text("physics: {n_spins: 2}\n", encoding="utf-8")
    code = main(["benchmark", "--config", str(broken), "--dry-run"])
    assert code == 2
