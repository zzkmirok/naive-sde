from __future__ import annotations

"""
Brownian motion (Wiener process) generation.

A standard Brownian motion W_t satisfies:
    1. W_0 = 0
    2. W_t has independent increments
    3. W_t - W_s ~ N(0, t - s) for 0 <= s < t
    4. W_t is continuous in t (almost surely)

The increments dW_i = W_{t_{i+1}} - W_{t_i} are generated as:
    dW_i = sqrt(dt) * Z_i,  where Z_i ~ N(0, 1)
"""

import numpy as np
from numpy.typing import NDArray


class BrownianMotion:
    """Generate sample paths of standard Brownian motion.

    Parameters
    ----------
    t_start : float
        Start time.
    t_end : float
        End time.
    n_steps : int
        Number of time steps.
    n_paths : int
        Number of independent sample paths.
    rng : np.random.Generator
        Random number generator. Must be supplied explicitly — no hidden
        global RNG state is used.  Create one with
        ``np.random.default_rng(seed)``.

    Attributes
    ----------
    t : NDArray[np.float64]
        Time grid of shape ``(n_steps + 1,)``.
    dt : float
        Time step size ``(t_end - t_start) / n_steps``.
    """

    def __init__(
        self,
        t_start: float = 0.0,
        t_end: float = 1.0,
        n_steps: int = 100,
        n_paths: int = 1,
        *,
        rng: np.random.Generator,
    ) -> None:
        if t_end <= t_start:
            raise ValueError("t_end must be greater than t_start")
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1")
        if n_paths < 1:
            raise ValueError("n_paths must be at least 1")

        self.t_start = t_start
        self.t_end = t_end
        self.n_steps = n_steps
        self.n_paths = n_paths
        self.dt = (t_end - t_start) / n_steps
        self.t = np.linspace(t_start, t_end, n_steps + 1)
        self._rng = rng

    def sample_increments(self) -> NDArray[np.float64]:
        """Generate Brownian increments dW.

        Draws from the internal ``rng`` passed at construction.

        Returns
        -------
        dW : NDArray[np.float64] of shape ``(n_paths, n_steps)``
            Each ``dW[i, j] ~ N(0, dt)``.
        """
        return self._rng.normal(0.0, np.sqrt(self.dt), size=(self.n_paths, self.n_steps))

    def sample_paths(self) -> NDArray[np.float64]:
        """Generate full Brownian motion paths W_t starting from W_0 = 0.

        Returns
        -------
        W : NDArray[np.float64] of shape ``(n_paths, n_steps + 1)``
            ``W[:, 0] = 0``, and ``W[:, k] = sum of increments up to step k``.
        """
        dW = self.sample_increments()
        W = np.zeros((self.n_paths, self.n_steps + 1))
        W[:, 1:] = np.cumsum(dW, axis=1)
        return W
