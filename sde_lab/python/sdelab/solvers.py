from __future__ import annotations

"""
SDE solvers for scalar Itô SDEs.

We solve:

    dX_t = f(t, X_t) dt + g(t, X_t) dW_t

where f is the drift, g is the diffusion, and W_t is a standard Brownian motion.

Euler-Maruyama Method
---------------------
The simplest strong approximation. Discretize on a grid t_0 < t_1 < ... < t_N:

    X_{n+1} = X_n + f(t_n, X_n) * dt + g(t_n, X_n) * dW_n

where dW_n = W_{t_{n+1}} - W_{t_n} ~ N(0, dt).

Strong order of convergence: 0.5.

Milstein Method (scalar noise)
-------------------------------
Adds a correction term involving the derivative of the diffusion:

    X_{n+1} = X_n + f(t_n, X_n) * dt + g(t_n, X_n) * dW_n
              + 0.5 * g(t_n, X_n) * g'(t_n, X_n) * (dW_n^2 - dt)

where g'(t, x) = dg/dx(t, x).

Strong order of convergence: 1.0.

For models where g does not depend on x (additive noise), Milstein
reduces to Euler-Maruyama because g' = 0.
"""

from typing import Callable

import numpy as np
from numpy.typing import NDArray


# Type alias for drift/diffusion: f(t, x) -> value
DriftFn = Callable[[float, NDArray], NDArray]
DiffusionFn = Callable[[float, NDArray], NDArray]
DiffusionDerivFn = Callable[[float, NDArray], NDArray]


def euler_maruyama(
    f: DriftFn,
    g: DiffusionFn,
    x0: float,
    t: NDArray,
    dW: NDArray,
) -> NDArray:
    """Euler-Maruyama solver for the scalar Itô SDE.

    Computes::

        X_{n+1} = X_n + f(t_n, X_n) * dt + g(t_n, X_n) * dW_n

    This is a deterministic function of its inputs — no internal
    randomness is used.  The caller is responsible for generating
    ``dW`` with an explicit RNG.

    Parameters
    ----------
    f : callable ``(t: float, x: NDArray) -> NDArray``
        Drift.  Receives ``x`` of shape ``(n_paths,)``, returns same shape.
    g : callable ``(t: float, x: NDArray) -> NDArray``
        Diffusion.  Same shape contract as *f*.
    x0 : float
        Initial condition X(t_0), broadcast to every path.
    t : NDArray of shape ``(n_steps + 1,)``
        Time grid.
    dW : NDArray of shape ``(n_paths, n_steps)``
        Pre-generated Brownian increments.  dtype is preserved in output.

    Returns
    -------
    X : NDArray of shape ``(n_paths, n_steps + 1)``
        Solution paths.  dtype matches *dW*.
    """
    n_paths, n_steps = dW.shape
    X = np.zeros((n_paths, n_steps + 1), dtype=dW.dtype)
    X[:, 0] = x0

    for i in range(n_steps):
        dt = t[i + 1] - t[i]
        X[:, i + 1] = (
            X[:, i]
            + f(t[i], X[:, i]) * dt
            + g(t[i], X[:, i]) * dW[:, i]
        )

    return X


def milstein(
    f: DriftFn,
    g: DiffusionFn,
    g_prime: DiffusionDerivFn,
    x0: float,
    t: NDArray,
    dW: NDArray,
) -> NDArray:
    """Milstein solver for the scalar Itô SDE.

    Adds a correction term to Euler-Maruyama::

        X_{n+1} = X_n + f*dt + g*dW + 0.5*g*g'*(dW^2 - dt)

    No internal randomness — ``dW`` must be supplied by the caller.

    Parameters
    ----------
    f : callable ``(t: float, x: NDArray) -> NDArray``
        Drift.  Input/output shape ``(n_paths,)``.
    g : callable
        Diffusion.  Same shape contract.
    g_prime : callable
        Derivative dg/dx.  Same shape contract.
    x0 : float
        Initial condition X(t_0).
    t : NDArray of shape ``(n_steps + 1,)``
        Time grid.
    dW : NDArray of shape ``(n_paths, n_steps)``
        Pre-generated Brownian increments.  dtype is preserved in output.

    Returns
    -------
    X : NDArray of shape ``(n_paths, n_steps + 1)``
        Solution paths.  dtype matches *dW*.
    """
    n_paths, n_steps = dW.shape
    X = np.zeros((n_paths, n_steps + 1), dtype=dW.dtype)
    X[:, 0] = x0

    for i in range(n_steps):
        dt = t[i + 1] - t[i]
        g_val = g(t[i], X[:, i])
        X[:, i + 1] = (
            X[:, i]
            + f(t[i], X[:, i]) * dt
            + g_val * dW[:, i]
            + 0.5 * g_val * g_prime(t[i], X[:, i]) * (dW[:, i] ** 2 - dt)
        )

    return X
