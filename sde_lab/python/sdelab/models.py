from __future__ import annotations

"""
Standard SDE models, each defined as drift f(t, x) and diffusion g(t, x).

All models follow the Itô SDE form:

    dX_t = f(t, X_t) dt + g(t, X_t) dW_t

Each model class provides:
    - ``drift(t, x)``  : the deterministic part
    - ``diffusion(t, x)`` : the stochastic part
    - ``diffusion_deriv(t, x)`` : dg/dx for the Milstein method
    - ``exact_mean`` / ``exact_var`` when closed-form moments exist

Shape convention
----------------
All drift / diffusion / diffusion_deriv methods follow::

    (t: float, x: NDArray of shape (n_paths,)) -> NDArray of shape (n_paths,)

They operate element-wise across paths and never broadcast to different
shapes.  dtype is preserved (output dtype matches input ``x``).


Brownian Motion
---------------
    dX_t = dt  (or dX_t = mu*dt + sigma*dW_t for a general version)

Simplest case: f = 0, g = 1, so X_t = W_t.
With drift and volatility: f = mu, g = sigma, so X_t = mu*t + sigma*W_t.


Geometric Brownian Motion (GBM)
-------------------------------
    dS_t = mu * S_t dt + sigma * S_t dW_t

Exact solution:
    S_t = S_0 * exp((mu - sigma^2/2)*t + sigma*W_t)

Used in the Black-Scholes model for stock prices.


Ornstein-Uhlenbeck (OU) Process
--------------------------------
    dX_t = theta * (mu - X_t) dt + sigma dW_t

Mean-reverting process. Parameters:
    theta > 0 : speed of mean reversion
    mu        : long-term mean
    sigma > 0 : volatility

Exact moments:
    E[X_t | X_0] = mu + (X_0 - mu) * exp(-theta * t)
    Var[X_t | X_0] = (sigma^2 / (2*theta)) * (1 - exp(-2*theta*t))

Note: diffusion g = sigma is constant (additive noise), so Milstein = Euler-Maruyama.


Vasicek Model
-------------
    dr_t = a * (b - r_t) dt + sigma dW_t

Equivalent to OU, used for interest rate modeling. Parameters:
    a > 0     : speed of mean reversion
    b         : long-term mean rate
    sigma > 0 : volatility

This is mathematically identical to OU with theta=a, mu=b.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class BrownianMotionSDE:
    """Brownian motion with drift: dX_t = mu*dt + sigma*dW_t.

    Parameters
    ----------
    mu : float
        Drift coefficient.
    sigma : float
        Diffusion coefficient.
    """

    mu: float = 0.0
    sigma: float = 1.0

    def drift(self, t: float, x: NDArray) -> NDArray:
        return np.full_like(x, self.mu)

    def diffusion(self, t: float, x: NDArray) -> NDArray:
        return np.full_like(x, self.sigma)

    def diffusion_deriv(self, t: float, x: NDArray) -> NDArray:
        """dg/dx = 0 (constant diffusion)."""
        return np.zeros_like(x)

    def exact_mean(self, t: float, x0: float) -> float:
        """E[X_t] = x0 + mu * t."""
        return x0 + self.mu * t

    def exact_var(self, t: float) -> float:
        """Var[X_t] = sigma^2 * t."""
        return self.sigma**2 * t


@dataclass
class GeometricBrownianMotion:
    """Geometric Brownian Motion: dS_t = mu * S_t dt + sigma * S_t dW_t.

    Parameters
    ----------
    mu : float
        Drift rate (expected return).
    sigma : float
        Volatility.
    """

    mu: float = 0.05
    sigma: float = 0.2

    def drift(self, t: float, x: NDArray) -> NDArray:
        return self.mu * x

    def diffusion(self, t: float, x: NDArray) -> NDArray:
        return self.sigma * x

    def diffusion_deriv(self, t: float, x: NDArray) -> NDArray:
        """dg/dx = sigma."""
        return np.full_like(x, self.sigma)

    def exact_solution(self, t: float, x0: float, W_t: NDArray) -> NDArray:
        """S_t = S_0 * exp((mu - sigma^2/2)*t + sigma*W_t)."""
        return x0 * np.exp((self.mu - 0.5 * self.sigma**2) * t + self.sigma * W_t)

    def exact_mean(self, t: float, x0: float) -> float:
        """E[S_t] = S_0 * exp(mu * t)."""
        return x0 * np.exp(self.mu * t)

    def exact_var(self, t: float, x0: float) -> float:
        """Var[S_t] = S_0^2 * exp(2*mu*t) * (exp(sigma^2*t) - 1)."""
        return x0**2 * np.exp(2 * self.mu * t) * (np.exp(self.sigma**2 * t) - 1)


@dataclass
class OrnsteinUhlenbeck:
    """Ornstein-Uhlenbeck process: dX_t = theta*(mu - X_t) dt + sigma dW_t.

    Parameters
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
        return self.theta * (self.mu - x)

    def diffusion(self, t: float, x: NDArray) -> NDArray:
        return np.full_like(x, self.sigma)

    def diffusion_deriv(self, t: float, x: NDArray) -> NDArray:
        """dg/dx = 0 (additive noise)."""
        return np.zeros_like(x)

    def exact_mean(self, t: float, x0: float) -> float:
        """E[X_t | X_0] = mu + (X_0 - mu) * exp(-theta * t)."""
        return self.mu + (x0 - self.mu) * np.exp(-self.theta * t)

    def exact_var(self, t: float) -> float:
        """Var[X_t | X_0] = (sigma^2 / (2*theta)) * (1 - exp(-2*theta*t))."""
        return (self.sigma**2 / (2 * self.theta)) * (1 - np.exp(-2 * self.theta * t))


@dataclass
class VasicekModel:
    """Vasicek interest rate model: dr_t = a*(b - r_t) dt + sigma dW_t.

    Mathematically identical to OU with theta=a, mu=b.

    Parameters
    ----------
    a : float
        Speed of mean reversion (> 0).
    b : float
        Long-term mean rate.
    sigma : float
        Volatility (> 0).
    """

    a: float = 0.5
    b: float = 0.05
    sigma: float = 0.01

    def drift(self, t: float, x: NDArray) -> NDArray:
        return self.a * (self.b - x)

    def diffusion(self, t: float, x: NDArray) -> NDArray:
        return np.full_like(x, self.sigma)

    def diffusion_deriv(self, t: float, x: NDArray) -> NDArray:
        """dg/dx = 0 (additive noise)."""
        return np.zeros_like(x)

    def exact_mean(self, t: float, x0: float) -> float:
        """E[r_t | r_0] = b + (r_0 - b) * exp(-a * t)."""
        return self.b + (x0 - self.b) * np.exp(-self.a * t)

    def exact_var(self, t: float) -> float:
        """Var[r_t | r_0] = (sigma^2 / (2*a)) * (1 - exp(-2*a*t))."""
        return (self.sigma**2 / (2 * self.a)) * (1 - np.exp(-2 * self.a * t))
