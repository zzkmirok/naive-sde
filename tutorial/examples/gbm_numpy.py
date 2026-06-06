"""
Example: Geometric Brownian Motion via Euler-Maruyama
=====================================================

Simulates GBM paths using the tutorial's Euler-Maruyama solver and
compares the Monte Carlo sample mean with the exact expectation.

    dS = mu * S dt + sigma * S dW

    E[S_T] = S_0 * exp(mu * T)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

# Allow importing from the tutorial directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from euler_maruyama_solution import euler_maruyama

# ----- Parameters -----
MU = 0.05       # drift rate
SIGMA = 0.3     # volatility
S0 = 100.0      # initial stock price
T = 1.0         # time horizon (years)
DT = 0.005      # time step
N_PATHS = 10_000

rng = np.random.default_rng(123)


def drift(t: float, x):
    return MU * x


def diffusion(t: float, x):
    return SIGMA * x


# ----- Simulate -----
ts, xs = euler_maruyama(drift, diffusion, S0, 0.0, T, DT, N_PATHS, rng=rng)

# ----- Results -----
mc_mean = np.mean(xs[:, -1])
mc_std = np.std(xs[:, -1])
exact_mean = S0 * math.exp(MU * T)

print(f"GBM Euler-Maruyama Simulation")
print(f"{'Parameters':>20s}: mu={MU}, sigma={SIGMA}, S0={S0}, T={T}, dt={DT}")
print(f"{'Paths':>20s}: {N_PATHS}")
print(f"{'MC mean S(T)':>20s}: {mc_mean:.4f}")
print(f"{'Exact E[S(T)]':>20s}: {exact_mean:.4f}")
print(f"{'MC std S(T)':>20s}: {mc_std:.4f}")
print(f"{'Relative error':>20s}: {abs(mc_mean - exact_mean) / exact_mean:.4%}")
