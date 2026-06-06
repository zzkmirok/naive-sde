"""
Tutorial: PyTorch Euler-Maruyama Solver
========================================

Fill in the blanks (marked ___) to implement an Euler-Maruyama solver
in PyTorch that preserves autograd.

Mathematical background
-----------------------
Same Itô SDE as before:

    X_{n+1} = X_n + f(t_n, X_n) * dt + g(t_n, X_n) * dW_n

Key PyTorch considerations
--------------------------
1. **No in-place ops**: Collect each step in a list, then ``torch.stack``
   at the end.  In-place writes like ``X[:, i+1] = ...`` break the
   autograd graph.

2. **Device / dtype**: Infer from the time grid ``ts`` and match
   everywhere — ``torch.full``, ``torch.randn`` etc. must use the same
   device and dtype.

3. **Generator**: Use ``torch.Generator`` for reproducibility instead of
   setting a global seed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


# =====================================================================
# Solver
# =====================================================================
def euler_maruyama_torch(
    sde,
    y0: float,
    ts: Tensor,
    n_paths: int,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Euler-Maruyama solver in PyTorch (autograd-safe).

    Parameters
    ----------
    sde : object
        Must have methods ``f(t, y) -> Tensor`` (drift) and
        ``g(t, y) -> Tensor`` (diffusion).  Both receive and return
        tensors of shape ``(n_paths,)``.
    y0 : float
        Initial condition, broadcast to all paths.
    ts : Tensor of shape ``(n_steps + 1,)``
        Time grid.
    n_paths : int
        Number of Monte Carlo paths.
    generator : torch.Generator or None
        RNG for reproducibility.

    Returns
    -------
    Y : Tensor of shape ``(n_paths, n_steps + 1)``
        Solution paths.  Same device and dtype as ``ts``.
    """
    device = ts.device
    dtype = ts.dtype
    n_steps = ts.shape[0] - 1

    # ---- Step 1: Initialise y with the initial condition ----
    #
    #   Use torch.full to create a tensor of shape (n_paths,) filled
    #   with y0, on the correct device and dtype.
    #
    y = torch.full((___, ), ___, device=___, dtype=___)  # <-- fill in

    # ---- Step 2: Start a list to collect each time step ----
    #
    #   We append y at each step and torch.stack at the end.
    #   This avoids in-place ops that break autograd.
    #
    steps = [___]  # <-- what goes first?

    # ---- Step 3: Time-stepping loop ----
    for i in range(n_steps):
        dt = ___  # <-- compute dt from ts (use .item() to get a Python float)

        # Generate dW ~ N(0, dt) for all paths.
        #
        #   dW = sqrt(dt) * Z,  Z ~ N(0, 1)
        #
        #   Use torch.randn(shape, device=..., dtype=..., generator=...)
        #
        dW = ___  # <-- fill in

        # Euler-Maruyama update (NO in-place ops!):
        #
        #   y_new = y + f(t, y) * dt + g(t, y) * dW
        #
        y = ___  # <-- fill in

        steps.append(y)

    # ---- Step 4: Stack into a (n_paths, n_steps + 1) tensor ----
    #
    #   Each element of `steps` has shape (n_paths,).
    #   Stack along dim=1 to get (n_paths, n_steps+1).
    #
    return torch.stack(___, dim=___)  # <-- fill in


# =====================================================================
# GBM model (SDE interface: f and g)
# =====================================================================
@dataclass
class GBM:
    """Geometric Brownian Motion: dS = mu*S dt + sigma*S dW."""

    mu: float = 0.05
    sigma: float = 0.3

    def f(self, t: float, y: Tensor) -> Tensor:
        """Drift: f(t, S) = mu * S."""
        return ___  # <-- fill in

    def g(self, t: float, y: Tensor) -> Tensor:
        """Diffusion: g(t, S) = sigma * S."""
        return ___  # <-- fill in

    def analytic_mean(self, t: float, y0: float) -> float:
        """E[S_t] = S_0 * exp(mu * t)."""
        return ___  # <-- fill in


# =====================================================================
# Learnable-drift model for the gradient test
# =====================================================================
class LearnableDriftGBM:
    """GBM where mu is a learnable ``torch.Tensor``.

    This lets us check that autograd flows through the solver.
    """

    def __init__(self, mu_init: float, sigma: float):
        # mu is a scalar tensor with requires_grad=True
        self.mu = torch.tensor(mu_init, dtype=torch.float64, requires_grad=True)
        self.sigma = sigma

    def f(self, t: float, y: Tensor) -> Tensor:
        """Drift: mu * y  (mu is a learnable tensor)."""
        return ___  # <-- fill in (use self.mu, which is a Tensor)

    def g(self, t: float, y: Tensor) -> Tensor:
        """Diffusion: sigma * y."""
        return ___  # <-- fill in


# =====================================================================
# Helper
# =====================================================================
def _make_gen(seed: int = 12345) -> torch.Generator:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    return gen


# =====================================================================
# Tests — fill in the assertions
# =====================================================================
def test_output_shape():
    """Output shape must be (n_paths, n_steps + 1)."""
    gbm = GBM()
    n_paths = 20
    ts = torch.linspace(0, 1, 101, dtype=torch.float64)

    Y = euler_maruyama_torch(gbm, 100.0, ts, n_paths, generator=_make_gen())

    assert Y.shape == ___  # <-- (n_paths, len(ts))


def test_gbm_mean():
    """MC mean of GBM at T should match E[S_T] = S_0 * exp(mu * T)."""
    gbm = GBM(mu=0.05, sigma=0.3)
    S0 = 100.0
    T = 1.0
    n_paths = 50_000
    ts = torch.linspace(0, T, 201, dtype=torch.float64)

    Y = euler_maruyama_torch(gbm, S0, ts, n_paths, generator=_make_gen())

    mc_mean = ___  # <-- mean of final column, as a Python float
    exact_mean = ___  # <-- gbm.analytic_mean(T, S0)

    # 1% relative tolerance with 50k paths.
    assert abs(mc_mean - exact_mean) / exact_mean < ___  # <-- fill in


def test_gradient_flow():
    """Gradient of E[Y_T] w.r.t. mu must be non-zero (autograd preserved)."""
    sde = LearnableDriftGBM(mu_init=0.05, sigma=0.3)
    ts = torch.linspace(0, 1, 51, dtype=torch.float64)

    Y = euler_maruyama_torch(sde, 100.0, ts, 200, generator=_make_gen())
    loss = ___  # <-- mean of the final time step

    loss.backward()

    assert sde.mu.grad is not None, "No gradient — autograd graph is broken"
    assert ___ != 0.0  # <-- check the gradient value is non-zero


# ---------------------------------------------------------------------------
# Run all tests when executed as a script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_output_shape()
    test_gbm_mean()
    test_gradient_flow()
    print("All tests passed!")
