"""
Tutorial: Brownian Increments with NumPy
========================================

Fill in the blanks (marked ___) to implement Brownian increment generation.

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
    # Step 1: If no rng is provided, create one.
    #
    #   Hint: use np.random.default_rng()
    #
    if rng is None:
        rng = ___  # <-- fill in

    # Step 2: Generate the increments.
    #
    #   We need n_paths x n_steps independent samples from N(0, dt).
    #   Recall: N(0, dt) = sqrt(dt) * N(0, 1).
    #
    #   Option A: rng.normal(loc, scale, size)
    #     - loc   = ___
    #     - scale = ___
    #     - size  = ___
    #
    #   Option B: rng.standard_normal(size) * ___
    #
    #   Choose one and fill in:
    #
    dW = rng.normal(___, ___, size=___)  # <-- fill in the three blanks

    return dW


# ---------------------------------------------------------------------------
# Tests — fill in the assertions
# ---------------------------------------------------------------------------
def test_shape():
    """The output shape must be (n_paths, n_steps)."""
    rng = np.random.default_rng(42)
    dt, n_steps, n_paths = 0.01, 100, 50

    dW = brownian_increments(dt, n_steps, n_paths, rng=rng)

    assert dW.shape == ___  # <-- what shape do you expect?


def test_mean():
    """E[dW] = 0.  With many samples the sample mean should be close to 0."""
    rng = np.random.default_rng(42)
    dt, n_steps, n_paths = 0.01, 1000, 5000

    dW = brownian_increments(dt, n_steps, n_paths, rng=rng)
    sample_mean = ___  # <-- compute the mean of ALL elements in dW

    # The mean should be approximately 0.
    # Hint: use np.testing.assert_allclose(actual, desired, atol=...)
    np.testing.assert_allclose(sample_mean, ___, atol=___)  # <-- fill in


def test_variance():
    """Var[dW] = dt.  With many samples the sample variance ≈ dt."""
    rng = np.random.default_rng(42)
    dt, n_steps, n_paths = 0.01, 1000, 5000

    dW = brownian_increments(dt, n_steps, n_paths, rng=rng)
    sample_var = ___  # <-- compute the variance of ALL elements in dW

    # The variance should be approximately dt.
    # Hint: use np.testing.assert_allclose(actual, desired, rtol=...)
    np.testing.assert_allclose(sample_var, ___, rtol=___)  # <-- fill in


def test_rng_none():
    """When rng=None, the function should still work (unseeded)."""
    dW = brownian_increments(0.01, 10, 5, rng=___)  # <-- what goes here?
    assert dW.shape == ___  # <-- expected shape?


# ---------------------------------------------------------------------------
# Run all tests when executed as a script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_shape()
    test_mean()
    test_variance()
    test_rng_none()
    print("All tests passed!")
