from __future__ import annotations

"""
Convergence diagnostics for SDE solvers.

Strong Convergence
------------------
Measures pathwise accuracy: E[|X_N - X(T)|] as dt -> 0.

For a method of strong order p:
    E[|X_N - X(T)|] ~ C * dt^p

We compute this by:
1. Generating a fine reference solution with very small dt.
2. Solving with progressively coarser dt.
3. Computing mean absolute error at terminal time.
4. Fitting log(error) vs log(dt) — slope should be ~p.

Expected strong orders:
    - Euler-Maruyama: p = 0.5
    - Milstein: p = 1.0


Weak Convergence
----------------
Measures accuracy of expectations: |E[phi(X_N)] - E[phi(X(T))]| as dt -> 0.

For a method of weak order q:
    |E[phi(X_N)] - E[phi(X(T))]| ~ C * dt^q

Typically phi(x) = x (mean) or phi(x) = x^2 (second moment).

We compute this by comparing sample means against exact moments.

Expected weak orders:
    - Euler-Maruyama: q = 1.0
    - Milstein: q = 1.0
"""

import numpy as np
from numpy.typing import NDArray

from typing import Callable

from sdelab.brownian import BrownianMotion
from sdelab.solvers import euler_maruyama, milstein, DriftFn, DiffusionFn, DiffusionDerivFn


def strong_convergence(
    f: DriftFn,
    g: DiffusionFn,
    x0: float,
    T: float,
    dt_values: list[float],
    n_paths: int = 1000,
    *,
    rng: np.random.Generator,
    solver: str = "euler_maruyama",
    g_prime: DiffusionDerivFn | None = None,
    exact_terminal: Callable[[NDArray], NDArray] | None = None,
    ref_dt_factor: int = 16,
) -> tuple[NDArray, NDArray]:
    """Compute strong convergence errors for a range of step sizes.

    Uses either an exact terminal value function or a fine-grid reference
    solution, subsampling the same Brownian path for pathwise comparison.

    No internal randomness is created — the caller supplies ``rng``.

    Parameters
    ----------
    f, g : callables
        Drift and diffusion.
    x0 : float
        Initial condition.
    T : float
        Terminal time.
    dt_values : list of float
        Step sizes to test (should be decreasing).
    n_paths : int
        Number of Monte Carlo paths.
    rng : np.random.Generator
        Explicit random number generator.
    solver : str
        ``"euler_maruyama"`` or ``"milstein"``.
    g_prime : callable or None
        Required for Milstein.
    exact_terminal : callable or None
        If provided, called as ``exact_terminal(W_T)`` -> X(T) for each
        path.  Uses the exact solution instead of a fine-grid reference.
    ref_dt_factor : int
        The reference solution uses ``dt_min / ref_dt_factor`` (ignored
        if *exact_terminal* is provided).

    Returns
    -------
    dt_array : NDArray of shape ``(len(dt_values),)``
        The step sizes tested.
    errors : NDArray of shape ``(len(dt_values),)``
        Mean absolute errors at terminal time for each dt.
    """
    dt_min = min(dt_values)
    dt_ref = dt_min / ref_dt_factor
    n_ref = int(round(T / dt_ref))
    dt_ref = T / n_ref  # exact

    # Generate fine Brownian increments
    dW_fine = rng.normal(0.0, np.sqrt(dt_ref), size=(n_paths, n_ref))

    if exact_terminal is not None:
        # Compute W_T from increments for exact solution
        W_T = dW_fine.sum(axis=1)
        X_ref_terminal = exact_terminal(W_T)
    else:
        t_fine = np.linspace(0.0, T, n_ref + 1)
        X_ref = euler_maruyama(f, g, x0, t_fine, dW_fine)
        X_ref_terminal = X_ref[:, -1]

    errors = np.zeros(len(dt_values))

    for idx, dt in enumerate(dt_values):
        n_steps = int(round(T / dt))
        step_ratio = int(round(dt / dt_ref))
        t_coarse = np.linspace(0.0, T, n_steps + 1)

        # Aggregate fine increments to coarse increments
        dW_coarse = np.zeros((n_paths, n_steps))
        for i in range(n_steps):
            start = i * step_ratio
            end = (i + 1) * step_ratio
            dW_coarse[:, i] = dW_fine[:, start:end].sum(axis=1)

        if solver == "euler_maruyama":
            X = euler_maruyama(f, g, x0, t_coarse, dW_coarse)
        elif solver == "milstein":
            if g_prime is None:
                raise ValueError("g_prime required for Milstein solver")
            X = milstein(f, g, g_prime, x0, t_coarse, dW_coarse)
        else:
            raise ValueError(f"Unknown solver: {solver}")

        errors[idx] = np.mean(np.abs(X[:, -1] - X_ref_terminal))

    return np.array(dt_values), errors


def weak_convergence(
    f: DriftFn,
    g: DiffusionFn,
    x0: float,
    T: float,
    dt_values: list[float],
    exact_mean: float,
    n_paths: int = 10000,
    *,
    rng: np.random.Generator,
    solver: str = "euler_maruyama",
    g_prime: DiffusionDerivFn | None = None,
) -> tuple[NDArray, NDArray]:
    """Compute weak convergence errors for a range of step sizes.

    Compares ``E[X_N]`` against an exact mean.  No internal randomness
    is created — the caller supplies ``rng``.

    Parameters
    ----------
    f, g : callables
        Drift and diffusion.
    x0 : float
        Initial condition.
    T : float
        Terminal time.
    dt_values : list of float
        Step sizes to test.
    exact_mean : float
        The true E[X(T)].
    n_paths : int
        Number of Monte Carlo paths.
    rng : np.random.Generator
        Explicit random number generator.
    solver : str
        ``"euler_maruyama"`` or ``"milstein"``.
    g_prime : callable or None
        Required for Milstein.

    Returns
    -------
    dt_array : NDArray of shape ``(len(dt_values),)``
        The step sizes tested.
    errors : NDArray of shape ``(len(dt_values),)``
        ``|E[X_N] - exact_mean|`` for each dt.
    """
    errors = np.zeros(len(dt_values))

    for idx, dt in enumerate(dt_values):
        n_steps = int(round(T / dt))
        # Spawn a child rng so each dt gets independent but reproducible samples
        child_rng = np.random.default_rng(rng.integers(0, 2**63))
        bm = BrownianMotion(0.0, T, n_steps, n_paths, rng=child_rng)
        t = bm.t
        dW = bm.sample_increments()

        if solver == "euler_maruyama":
            X = euler_maruyama(f, g, x0, t, dW)
        elif solver == "milstein":
            if g_prime is None:
                raise ValueError("g_prime required for Milstein solver")
            X = milstein(f, g, g_prime, x0, t, dW)
        else:
            raise ValueError(f"Unknown solver: {solver}")

        errors[idx] = np.abs(np.mean(X[:, -1]) - exact_mean)

    return np.array(dt_values), errors


def fit_convergence_order(dt_values: NDArray, errors: NDArray) -> tuple[float, float]:
    """Fit log(error) = p * log(dt) + c via least squares.

    Parameters
    ----------
    dt_values : NDArray
        Step sizes.
    errors : NDArray
        Corresponding errors.

    Returns
    -------
    p : float
        Estimated convergence order.
    c : float
        Intercept (log of constant).
    """
    log_dt = np.log(dt_values)
    log_err = np.log(errors)
    p, c = np.polyfit(log_dt, log_err, 1)
    return p, c
