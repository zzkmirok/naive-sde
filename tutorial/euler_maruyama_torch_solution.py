"""
Tutorial: PyTorch Euler-Maruyama Solver — SOLUTION
====================================================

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

    # Initialise y with the initial condition.
    y = torch.full((n_paths,), y0, device=device, dtype=dtype)

    # Collect steps in a list — avoids in-place ops that break autograd.
    steps = [y]

    for i in range(n_steps):
        dt = (ts[i + 1] - ts[i]).item()

        # dW ~ N(0, dt) = sqrt(dt) * N(0, 1)
        dW = math.sqrt(dt) * torch.randn(
            n_paths, device=device, dtype=dtype, generator=generator,
        )

        # Euler-Maruyama update (NO in-place ops).
        y = y + sde.f(ts[i].item(), y) * dt + sde.g(ts[i].item(), y) * dW
        steps.append(y)

    return torch.stack(steps, dim=1)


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
        return self.mu * y

    def g(self, t: float, y: Tensor) -> Tensor:
        """Diffusion: g(t, S) = sigma * S."""
        return self.sigma * y

    def analytic_mean(self, t: float, y0: float) -> float:
        """E[S_t] = S_0 * exp(mu * t)."""
        return y0 * math.exp(self.mu * t)


# =====================================================================
# Learnable-drift model for the gradient test
# =====================================================================
class LearnableDriftGBM:
    """GBM where mu is a learnable ``torch.Tensor``.

    This lets us check that autograd flows through the solver.
    """

    def __init__(self, mu_init: float, sigma: float):
        self.mu = torch.tensor(mu_init, dtype=torch.float64, requires_grad=True)
        self.sigma = sigma

    def f(self, t: float, y: Tensor) -> Tensor:
        """Drift: mu * y  (mu is a learnable tensor)."""
        return self.mu * y

    def g(self, t: float, y: Tensor) -> Tensor:
        """Diffusion: sigma * y."""
        return self.sigma * y


# =====================================================================
# Helper
# =====================================================================
def _make_gen(seed: int = 12345) -> torch.Generator:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    return gen


# =====================================================================
# Tests
# =====================================================================
def test_output_shape():
    """Output shape must be (n_paths, n_steps + 1)."""
    gbm = GBM()
    n_paths = 20
    ts = torch.linspace(0, 1, 101, dtype=torch.float64)

    Y = euler_maruyama_torch(gbm, 100.0, ts, n_paths, generator=_make_gen())

    assert Y.shape == (n_paths, 101), f"Expected {(n_paths, 101)}, got {Y.shape}"


def test_gbm_mean():
    """MC mean of GBM at T should match E[S_T] = S_0 * exp(mu * T)."""
    gbm = GBM(mu=0.05, sigma=0.3)
    S0 = 100.0
    T = 1.0
    n_paths = 50_000
    ts = torch.linspace(0, T, 201, dtype=torch.float64)

    Y = euler_maruyama_torch(gbm, S0, ts, n_paths, generator=_make_gen())

    mc_mean = Y[:, -1].mean().item()
    exact_mean = gbm.analytic_mean(T, S0)

    # 1% relative tolerance with 50k paths.
    assert abs(mc_mean - exact_mean) / exact_mean < 0.01, (
        f"MC mean {mc_mean:.4f} vs exact {exact_mean:.4f}"
    )


def test_gradient_flow():
    """Gradient of E[Y_T] w.r.t. mu must be non-zero (autograd preserved)."""
    sde = LearnableDriftGBM(mu_init=0.05, sigma=0.3)
    ts = torch.linspace(0, 1, 51, dtype=torch.float64)

    Y = euler_maruyama_torch(sde, 100.0, ts, 200, generator=_make_gen())
    loss = Y[:, -1].mean()
    loss.backward()

    assert sde.mu.grad is not None, "No gradient — autograd graph is broken"
    assert sde.mu.grad.item() != 0.0, "Gradient is zero — autograd graph is broken"


# ---------------------------------------------------------------------------
# Run all tests when executed as a script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_output_shape()
    test_gbm_mean()
    test_gradient_flow()
    print("All tests passed!")
