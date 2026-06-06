"""
Tutorial: SDE Models with NumPy — SOLUTION
============================================

Mathematical background
-----------------------

Geometric Brownian Motion (GBM)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    dS_t = mu * S_t dt + sigma * S_t dW_t

Exact moments:
    E[S_t]   = S_0 * exp(mu * t)
    Var[S_t] = S_0^2 * exp(2*mu*t) * (exp(sigma^2 * t) - 1)

Ornstein-Uhlenbeck (OU) Process
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    dX_t = theta * (mu - X_t) dt + sigma dW_t

Exact moments:
    E[X_t | X_0]   = mu + (X_0 - mu) * exp(-theta * t)
    Var[X_t | X_0] = (sigma^2 / (2*theta)) * (1 - exp(-2*theta*t))
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from brownian_increments_solution import brownian_increments
from euler_maruyama_solution import euler_maruyama


# =====================================================================
# Model 1: Geometric Brownian Motion
# =====================================================================
@dataclass
class GeometricBrownianMotion:
    """GBM: dS = mu * S dt + sigma * S dW.

    Attributes
    ----------
    mu : float
        Drift rate (expected return).
    sigma : float
        Volatility.
    """

    mu: float = 0.05
    sigma: float = 0.2

    def drift(self, t: float, x: NDArray) -> NDArray:
        """f(t, S) = mu * S."""
        return self.mu * x

    def diffusion(self, t: float, x: NDArray) -> NDArray:
        """g(t, S) = sigma * S."""
        return self.sigma * x

    def analytic_mean(self, t: float, x0: float) -> float:
        """E[S_t] = S_0 * exp(mu * t)."""
        return x0 * math.exp(self.mu * t)

    def analytic_variance(self, t: float, x0: float) -> float:
        """Var[S_t] = S_0^2 * exp(2*mu*t) * (exp(sigma^2 * t) - 1)."""
        return x0**2 * math.exp(2 * self.mu * t) * (math.exp(self.sigma**2 * t) - 1)


# =====================================================================
# Model 2: Ornstein-Uhlenbeck
# =====================================================================
@dataclass
class OrnsteinUhlenbeck:
    """OU process: dX = theta * (mu - X) dt + sigma dW.

    Attributes
    ----------
    theta : float
        Speed of mean reversion (> 0).
    mu : float
        Long-term mean.
    sigma : float
        Volatility (> 0).
    """

    theta: float = 1.0
    mu: float = 0.0
    sigma: float = 0.3

    def drift(self, t: float, x: NDArray) -> NDArray:
        """f(t, X) = theta * (mu - X)."""
        return self.theta * (self.mu - x)

    def diffusion(self, t: float, x: NDArray) -> NDArray:
        """g(t, X) = sigma (constant — additive noise)."""
        return np.full_like(x, self.sigma)

    def analytic_mean(self, t: float, x0: float) -> float:
        """E[X_t | X_0] = mu + (X_0 - mu) * exp(-theta * t)."""
        return self.mu + (x0 - self.mu) * math.exp(-self.theta * t)

    def analytic_variance(self, t: float) -> float:
        """Var[X_t | X_0] = (sigma^2 / (2*theta)) * (1 - exp(-2*theta*t))."""
        return (self.sigma**2 / (2 * self.theta)) * (1 - math.exp(-2 * self.theta * t))


# =====================================================================
# Helper: simulate and collect terminal values
# =====================================================================
def _simulate_terminal(model, x0, T, dt, n_paths, rng):
    """Run euler_maruyama and return the final values xs[:, -1]."""
    ts, xs = euler_maruyama(
        model.drift,
        model.diffusion,
        x0,
        0.0,
        T,
        dt,
        n_paths,
        rng=rng,
    )
    return xs[:, -1]


# =====================================================================
# Tests
# =====================================================================

# ----- GBM tests -----
def test_gbm_mean():
    """Monte Carlo mean of GBM should match E[S_T] = S_0 * exp(mu * T)."""
    rng = np.random.default_rng(42)
    gbm = GeometricBrownianMotion(mu=0.05, sigma=0.3)
    S0, T, dt, n_paths = 100.0, 1.0, 0.005, 50_000

    terminal = _simulate_terminal(gbm, S0, T, dt, n_paths, rng)

    mc_mean = np.mean(terminal)
    exact_mean = gbm.analytic_mean(T, S0)

    # 1% relative tolerance is safe with 50k paths.
    np.testing.assert_allclose(mc_mean, exact_mean, rtol=0.01)


def test_gbm_variance():
    """Monte Carlo variance of GBM should match the analytic formula."""
    rng = np.random.default_rng(42)
    gbm = GeometricBrownianMotion(mu=0.05, sigma=0.3)
    S0, T, dt, n_paths = 100.0, 1.0, 0.005, 50_000

    terminal = _simulate_terminal(gbm, S0, T, dt, n_paths, rng)

    mc_var = np.var(terminal)
    exact_var = gbm.analytic_variance(T, S0)

    # 5% relative tolerance — variance converges slower than mean.
    np.testing.assert_allclose(mc_var, exact_var, rtol=0.05)


# ----- OU tests -----
def test_ou_mean():
    """Monte Carlo mean of OU should match E[X_T] = mu + (X0 - mu)*exp(-theta*T)."""
    rng = np.random.default_rng(42)
    ou = OrnsteinUhlenbeck(theta=2.0, mu=1.0, sigma=0.5)
    x0, T, dt, n_paths = 0.0, 2.0, 0.005, 50_000

    terminal = _simulate_terminal(ou, x0, T, dt, n_paths, rng)

    mc_mean = np.mean(terminal)
    exact_mean = ou.analytic_mean(T, x0)

    np.testing.assert_allclose(mc_mean, exact_mean, rtol=0.01)


def test_ou_variance():
    """Monte Carlo variance of OU should match the analytic formula."""
    rng = np.random.default_rng(42)
    ou = OrnsteinUhlenbeck(theta=2.0, mu=1.0, sigma=0.5)
    x0, T, dt, n_paths = 0.0, 2.0, 0.005, 50_000

    terminal = _simulate_terminal(ou, x0, T, dt, n_paths, rng)

    mc_var = np.var(terminal)
    exact_var = ou.analytic_variance(T)

    # 5% relative tolerance for variance.
    np.testing.assert_allclose(mc_var, exact_var, rtol=0.05)


def test_ou_mean_reversion():
    """After a long time, the OU mean should be close to mu regardless of x0."""
    rng = np.random.default_rng(42)
    ou = OrnsteinUhlenbeck(theta=2.0, mu=5.0, sigma=0.5)
    x0 = -10.0  # far from mu
    T = 10.0     # long enough for mean reversion

    exact_mean = ou.analytic_mean(T, x0)

    # After T=10 with theta=2, exp(-theta*T) = exp(-20) ≈ 0 so mean ≈ mu.
    np.testing.assert_allclose(exact_mean, ou.mu, atol=1e-6)


# ---------------------------------------------------------------------------
# Run all tests when executed as a script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_gbm_mean()
    test_gbm_variance()
    test_ou_mean()
    test_ou_variance()
    test_ou_mean_reversion()
    print("All tests passed!")
