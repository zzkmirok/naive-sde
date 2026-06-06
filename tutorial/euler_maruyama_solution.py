"""
Tutorial: Euler-Maruyama Solver with NumPy — SOLUTION
=====================================================

Mathematical background
-----------------------
We solve the scalar Itô SDE:

    dX_t = f(t, X_t) dt + g(t, X_t) dW_t

where f is the **drift**, g is the **diffusion**, and W_t is a standard
Brownian motion.

The Euler-Maruyama discretisation on a uniform grid with step dt is:

    X_{n+1} = X_n + f(t_n, X_n) * dt + g(t_n, X_n) * dW_n

where dW_n ~ N(0, dt).

Geometric Brownian Motion (GBM)
-------------------------------
A key test case.  The SDE is:

    dS = mu * S dt + sigma * S dW

with drift f(t, S) = mu * S and diffusion g(t, S) = sigma * S.

The exact expectation at time T is:

    E[S_T] = S_0 * exp(mu * T)
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

# We reuse the brownian_increments function from the previous tutorial.
from brownian_increments_solution import brownian_increments


def euler_maruyama(
    drift,
    diffusion,
    x0: float,
    t0: float,
    t1: float,
    dt: float,
    n_paths: int,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Euler-Maruyama solver for a scalar Itô SDE.

    Solves  dX = drift(t, X) dt + diffusion(t, X) dW  from t0 to t1.

    Parameters
    ----------
    drift : callable (t: float, x: NDArray) -> NDArray
        Drift coefficient f(t, x).
    diffusion : callable (t: float, x: NDArray) -> NDArray
        Diffusion coefficient g(t, x).
    x0 : float
        Initial condition X(t0), broadcast to all paths.
    t0 : float
        Start time.
    t1 : float
        End time (t1 > t0).
    dt : float
        Time step size.
    n_paths : int
        Number of independent Monte Carlo paths.
    rng : np.random.Generator or None
        Random number generator.

    Returns
    -------
    ts : NDArray of shape (n_steps + 1,)
        Time grid from t0 to t1.
    xs : NDArray of shape (n_paths, n_steps + 1)
        Simulated paths.
    """
    # Step 1: Build the time grid.
    n_steps = int(round((t1 - t0) / dt))
    ts = np.linspace(t0, t1, n_steps + 1)

    # Step 2: Generate Brownian increments using the previous tutorial's function.
    dW = brownian_increments(dt, n_steps, n_paths, rng=rng)

    # Step 3: Allocate the solution array and set the initial condition.
    xs = np.zeros((n_paths, n_steps + 1))
    xs[:, 0] = x0

    # Step 4: Time-stepping loop — the core Euler-Maruyama update.
    #
    #   X_{i+1} = X_i + f(t_i, X_i) * dt + g(t_i, X_i) * dW_i
    #
    for i in range(n_steps):
        xs[:, i + 1] = (
            xs[:, i]
            + drift(ts[i], xs[:, i]) * dt
            + diffusion(ts[i], xs[:, i]) * dW[:, i]
        )

    return ts, xs


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

# GBM parameters for testing
MU = 0.05
SIGMA = 0.3
S0 = 100.0
T = 1.0


def gbm_drift(t: float, x: NDArray) -> NDArray:
    """Drift of GBM: f(t, S) = mu * S."""
    return MU * x


def gbm_diffusion(t: float, x: NDArray) -> NDArray:
    """Diffusion of GBM: g(t, S) = sigma * S."""
    return SIGMA * x


def test_output_shapes():
    """ts and xs must have the correct shapes."""
    rng = np.random.default_rng(42)
    dt = 0.01

    ts, xs = euler_maruyama(gbm_drift, gbm_diffusion, S0, 0.0, T, dt, 100, rng=rng)

    expected_steps = int(round(T / dt))
    assert ts.shape == (expected_steps + 1,), f"ts shape: {ts.shape}"
    assert xs.shape == (100, expected_steps + 1), f"xs shape: {xs.shape}"


def test_initial_condition():
    """All paths must start at x0."""
    rng = np.random.default_rng(42)

    ts, xs = euler_maruyama(gbm_drift, gbm_diffusion, S0, 0.0, T, 0.01, 50, rng=rng)

    np.testing.assert_allclose(xs[:, 0], S0)


def test_gbm_mean():
    """E[S_T] = S_0 * exp(mu * T).  Monte Carlo mean should be close."""
    rng = np.random.default_rng(42)
    n_paths = 50_000
    dt = 0.005

    ts, xs = euler_maruyama(
        gbm_drift, gbm_diffusion, S0, 0.0, T, dt, n_paths, rng=rng,
    )

    mc_mean = np.mean(xs[:, -1])
    exact_mean = S0 * math.exp(MU * T)

    # 1% relative tolerance is safe with 50k paths and small dt.
    np.testing.assert_allclose(mc_mean, exact_mean, rtol=0.01)


def test_rng_none():
    """Calling with rng=None should work (uses unseeded RNG)."""
    ts, xs = euler_maruyama(gbm_drift, gbm_diffusion, S0, 0.0, T, 0.01, 10, rng=None)
    assert xs.shape[0] == 10
    assert xs.shape[1] == int(round(T / 0.01)) + 1


# ---------------------------------------------------------------------------
# Run all tests when executed as a script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_output_shapes()
    test_initial_condition()
    test_gbm_mean()
    test_rng_none()
    print("All tests passed!")
