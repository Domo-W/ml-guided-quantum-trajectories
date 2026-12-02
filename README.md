# Learned backward-observable guidance

This project asks a practical question about a small noisy quantum system: can a cheap learned forecast help us estimate one number with less computer time?

The system is a short chain of spins. They start all pointing up, then evolve under an Ising interaction while local noise slowly scrambles their phase. At a fixed later time we want one average: how much a single spin points along X. Simulating the full quantum state gets expensive as the chain gets longer, so the usual workaround is to simulate many random pure-state paths, called trajectories, and average them. Each path is a noisy guess. Getting a trustworthy average means running a lot of them.

The idea here is to steer those random choices with a small model of how the target observable is changing. The steering is built so it does not change the physics. The average of the paths is still an honest estimate of the same number. What we hope changes is the spread. If each path is a less noisy guess, fewer paths, and less wall-clock time, should be enough to hit a set accuracy.

The accuracy target is an RMSE of 0.02. The main chain has 8 spins. Shorter chains of 4 and 6 spins are there to check the method before spending time on the larger one. The full comparison has not been run yet. What is here is the simulator, the settings, the tests, and a CPU environment.

## What gets compared

Every method is trying to produce that same final number. They differ in how much randomness they still have to average away, and in how much time they spend getting ready.

- **Ordinary trajectories** just average the random paths.
- **Local guide** steers each path with the observable itself.
- **Equation guide** steers with the forecast you can derive from the known equations of motion, projected onto a small set of spin operators.
- **Learned guide** fits a small linear model on simulated examples, then uses that model as the forecast.
- **Control variate** keeps the original random paths and subtracts a correction whose average is zero, so the estimate stays honest while the noise drops.
- **Predictor alone** skips the trajectories and just reads the number off the learned model. Its error is bias, and there is no sampling knob to turn.

A run is scored on time as well as error. Setup counts: building the operators, fitting the model, and any pilot runs used to choose how many trajectories to launch. A method only wins if it reaches the accuracy target sooner, not if it merely looks better on a single batch.

## How the repo is laid out

`configs/` holds the problem in plain YAML. `ising8.yaml` is the main study. `ising4.yaml` and `ising6.yaml` are the same physics on the smaller chains used for checks.

`src/bogqt/` is the simulator.

- `physics.py` and `channels.py` define the spin chain, the noise, and one time step.
- `trajectories.py` and `mixing.py` run the random paths and apply the steering.
- `features.py`, `learning.py`, `guides.py`, and `regression.py` turn the observable into a small set of features and fit the forecast.
- `control_variate.py` is the zero-mean correction.
- `reference.py` computes a slower exact answer to compare against.
- `benchmark.py`, `cost.py`, `plotting.py`, and `cli.py` time the methods, record the error, and expose the commands.

`tests/` checks the small cases where the right answer is known exactly. It does not run the 8-spin study.

`data/`, `models/`, `results/`, and `figures/` are empty on purpose. Future runs write datasets, fitted guides, tables, and plots there.

`pyproject.toml` and `requirements-lock.txt` describe the Python package and the exact CPU environment that was installed.

## Setup

Python 3.11 is the intended interpreter. From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
bogqt env
```

Install the CPU torch wheel first. The lock file pins `torch==2.15.0+cpu`, and installing that pin from the ordinary package index can pull a CUDA build instead. On Bash, use `python3.11` and `source .venv/bin/activate`. `bogqt env` checks the stack with a tiny complex-number multiply. `pytest` runs the identity checks.
