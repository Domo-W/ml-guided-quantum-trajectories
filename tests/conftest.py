import pytest

from bogqt.config import ExperimentConfig
from bogqt.trajectories import Simulation


@pytest.fixture
def tiny() -> ExperimentConfig:
    return ExperimentConfig.tiny()


@pytest.fixture
def sim(tiny) -> Simulation:
    return Simulation(tiny)
