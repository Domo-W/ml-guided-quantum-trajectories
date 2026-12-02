"""Backward-observable guidance for quantum trajectories.

The discrete dephasing convention used throughout is

    rho_dot = -i [H, rho] + gamma * sum_i (Z_i rho Z_i - rho),

with collapse operators L_i = sqrt(gamma) Z_i. Isolated coherences decay as
exp(-2 gamma t). Sampling probabilities always come from the Kraus branch
norms of a channel-preserving rotation. Learned scores are never used as
probabilities, and trajectories are not importance-weighted.
"""

__version__ = "0.1.0"
