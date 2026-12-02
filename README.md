# Learned backward-observable guidance

Reproducible simulator for a fixed open Ising chain. It compares ordinary quantum trajectories with channel-preserving rotations driven by a small linear model of observable dynamics. The question is whether that guide lowers the wall-clock cost of estimating one final observable to a set absolute accuracy.

The discrete noise convention is

```text
rho_dot = -i [H, rho] + gamma * sum_i (Z_i rho Z_i - rho)
L_i = sqrt(gamma) Z_i
```

Isolated coherences decay as `exp(-2 gamma t)`. A symmetric step is a Hamiltonian half step, exact single-site dephasing on each site, and a second Hamiltonian half step. Sampling probabilities are the norms of the rotated Kraus branches. Learned scores are not used as probabilities, and trajectories are not importance-weighted.

This tree is the code, configuration, and CPU environment. The staged experiment matrix (N=8 pilots, 20 production replicates, ablations, and figures from those runs) has not been executed.

## Setup

Python 3.11 is the intended interpreter. From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
```

Install the CPU torch wheel first. `requirements-lock.txt` pins `torch==2.15.0+cpu`, and a later plain PyPI resolve of that pin can select a CUDA build. The lock file is the freeze of the environment that was actually installed.

Bash is the same sequence with `python3.11` and `source .venv/bin/activate`. GPU runs need the wheel from the [PyTorch install selector](https://pytorch.org/get-started/locally/) for the local driver. Keep `complex128` until a reduced-precision check has been measured.

Check the stack, including a 2×2 complex matmul:

```powershell
bogqt env
pytest
```

## Layout

| Path | Role |
|---|---|
| `configs/ising8.yaml` | Primary physics, training, and benchmark settings |
| `configs/ising4.yaml`, `configs/ising6.yaml` | Same problem at the validation sizes |
| `src/bogqt/physics.py` | Hamiltonian, initial state, observable |
| `src/bogqt/channels.py` | Shared discrete channel and local-gate propagator |
| `src/bogqt/reference.py` | QuTiP Lindblad solve and exact discrete density evolution |
| `src/bogqt/trajectories.py` | Batched CPU/CUDA trajectories |
| `src/bogqt/features.py` | Matrix-free Pauli features |
| `src/bogqt/learning.py` | Dataset, ridge fit, frozen guide |
| `src/bogqt/guides.py` | Learned, equation-derived, and local guides |
| `src/bogqt/mixing.py` | Two-branch channel-preserving rotation |
| `src/bogqt/control_variate.py` | Zero-mean correction and separate beta calibration |
| `src/bogqt/benchmark.py` | Pilots, replicates, cost and memory |
| `src/bogqt/cli.py` | Command entry points |
| `tests/` | Identities and tiny exact checks |
| `data/`, `models/`, `results/`, `figures/` | Generated datasets, guides, records, plots |

## Commands

These are the study entry points. They are not launched by the setup.

```powershell
bogqt reference --config configs/ising8.yaml --out results/reference
bogqt sample --config configs/ising8.yaml --method ordinary --trajectories 256 --out results/sample
bogqt generate-data --config configs/ising8.yaml --out data/ising8
bogqt fit --config configs/ising8.yaml --data data/ising8 --out models/ising8
bogqt oracle-check --config configs/ising4.yaml --out results/oracle
bogqt benchmark --config configs/ising8.yaml --model models/ising8 --out results/benchmark
bogqt benchmark --config configs/ising8.yaml --dry-run
bogqt profile --config configs/ising8.yaml --out results/profile
bogqt plot --results results/benchmark --out figures/benchmark
```

`--gamma`, `--device`, `--seed`, `--time-step`, `--n-spins`, `--batch-size`, and `--feature-basis` override the file. Each result directory stores the resolved config. Dataset and model files carry a fingerprint of the Hamiltonian, time step, propagator, and feature basis; a mismatch is refused.

## Method notes

The equation-derived guide is the orthogonal projection of the adjoint of this discrete channel onto the selected Pauli basis. It is not a DO-QSD integrator. Inside one learned block, substep guides are that same projection pulled back from the next model boundary. Model boundaries themselves use `a -> M.T a`. The final coefficient vector is the chosen single-site observable.

The control variate is computed on the original dephasing branches. Its increment subtracts the exact two-branch conditional expectation of the frozen guide. `beta = 1` unless calibration is enabled, in which case beta comes from a separate pilot and is then frozen.

Preparation for one answer includes operator setup, training, guide construction, and pilots. It is not divided by the number of evaluation replicates. Continuous and discrete references are study costs. If the time-step bias already exceeds the RMSE target, the runner records that more trajectories cannot fix it.

If a guide equalizes its branch predictions and sits within operator norm `eta` of the exact remaining-time observable, the conditional variance of the exact branch predictions is at most `eta^2`. Summing those bounds is a loose martingale upper bound, not a certificate from regression RMSE. A positive scale or an identity shift can leave the rotation unchanged.

## Tests and the study

`pytest` checks Kraus identities, reference agreement, oracle equalization, the control-variate mean, and the ridge solver. It does not fit the N=8 model or run the 20-batch comparison. Production settings live in `configs/ising8.yaml`: three noise strengths, six methods, RMSE 0.02, 256 pilot trajectories, and 20 replicates.
