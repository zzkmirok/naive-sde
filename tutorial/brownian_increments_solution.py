"""
Tutorial: Brownian Increments with NumPy — SOLUTION
====================================================

Mathematical background
-----------------------
A Brownian increment dW over a time step dt is drawn from a normal distribution:

    dW ~ N(0, dt)

This means:
    - E[dW] = 0           (zero mean)
    - Var[dW] = dt         (variance equals the time step)
    - std[dW] = sqrt(dt)   (standard deviation)

We can generate dW as:
    dW = sqrt(dt) * Z,  where Z ~ N(0, 1)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def brownian_increments(
    dt: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Generate Brownian motion increments dW ~ N(0, dt).

    Each increment dW_i is an independent draw from a normal distribution
    with mean 0 and variance dt.  Equivalently:

        dW_i = sqrt(dt) * Z_i,   Z_i ~ N(0, 1)

    Parameters
    ----------
    dt : float
        Time step size (must be > 0).
    n_steps : int
        Number of time steps.
    n_paths : int
        Number of independent paths (samples).
    rng : np.random.Generator or None
        Random number generator.  If None, a new unseeded generator is
        created via ``np.random.default_rng()``.

    Returns
    -------
    dW : NDArray[np.float64] of shape (n_paths, n_steps)
        Matrix of Brownian increments.
    """
    if rng is None:
        rng = np.random.default_rng()

    #   rng.normal(loc=0, scale=sqrt(dt), size=(n_paths, n_steps))
    #
    # loc   = 0.0        because E[dW] = 0
    # scale = sqrt(dt)   because std[dW] = sqrt(Var[dW]) = sqrt(dt)
    # size  = (n_paths, n_steps)  one increment per path per time step
    dW = rng.normal(0.0, np.sqrt(dt), size=(n_paths, n_steps))

    return dW


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_shape():
    """The output shape must be (n_paths, n_steps)."""
    rng = np.random.default_rng(42)
    dt, n_steps, n_paths = 0.01, 100, 50

    dW = brownian_increments(dt, n_steps, n_paths, rng=rng)

    assert dW.shape == (n_paths, n_steps), f"Expected {(n_paths, n_steps)}, got {dW.shape}"


def test_mean():
    """E[dW] = 0.  With many samples the sample mean should be close to 0."""
    rng = np.random.default_rng(42)
    dt, n_steps, n_paths = 0.01, 1000, 5000

    dW = brownian_increments(dt, n_steps, n_paths, rng=rng)
    sample_mean = np.mean(dW)

    # With 5_000_000 samples, the standard error of the mean is
    # sqrt(dt / (n_paths * n_steps)) ≈ 4.5e-5, so atol=1e-3 is very safe.
    np.testing.assert_allclose(sample_mean, 0.0, atol=1e-3)


def test_variance():
    """Var[dW] = dt.  With many samples the sample variance ≈ dt."""
    rng = np.random.default_rng(42)
    dt, n_steps, n_paths = 0.01, 1000, 5000

    dW = brownian_increments(dt, n_steps, n_paths, rng=rng)
    sample_var = np.var(dW)

    # 1% relative tolerance is very safe with 5M samples.
    np.testing.assert_allclose(sample_var, dt, rtol=0.01)


def test_rng_none():
    """When rng=None, the function should still work (unseeded)."""
    dW = brownian_increments(0.01, 10, 5, rng=None)
    assert dW.shape == (5, 10)


# ---------------------------------------------------------------------------
# Run all tests when executed as a script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_shape()
    test_mean()
    test_variance()
    test_rng_none()
    print("All tests passed!")
