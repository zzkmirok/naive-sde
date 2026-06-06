from __future__ import annotations

"""
Standard SDE models using PyTorch tensors.

See sdelab.models for mathematical details.

Shape convention
----------------
All drift / diffusion / diffusion_deriv methods follow::

    (t: float, x: Tensor of shape (n_paths,)) -> Tensor of shape (n_paths,)

Output tensors always match the ``device`` and ``dtype`` of the input
tensor *x*.  No hidden tensor allocations with different device/dtype.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class BrownianMotionSDE:
    """Brownian motion with drift: dX_t = mu*dt + sigma*dW_t."""

    mu: float = 0.0
    sigma: float = 1.0

    def drift(self, t: float, x: Tensor) -> Tensor:
        return torch.full_like(x, self.mu)

    def diffusion(self, t: float, x: Tensor) -> Tensor:
        return torch.full_like(x, self.sigma)

    def diffusion_deriv(self, t: float, x: Tensor) -> Tensor:
        return torch.zeros_like(x)


@dataclass
class GeometricBrownianMotion:
    """GBM: dS_t = mu * S_t dt + sigma * S_t dW_t."""

    mu: float = 0.05
    sigma: float = 0.2

    def drift(self, t: float, x: Tensor) -> Tensor:
        return self.mu * x

    def diffusion(self, t: float, x: Tensor) -> Tensor:
        return self.sigma * x

    def diffusion_deriv(self, t: float, x: Tensor) -> Tensor:
        return torch.full_like(x, self.sigma)

    def exact_solution(self, t: float, x0: float, W_t: Tensor) -> Tensor:
        """S_t = S_0 * exp((mu - sigma^2/2)*t + sigma*W_t).

        Output has the same device and dtype as *W_t*.
        """
        return x0 * torch.exp((self.mu - 0.5 * self.sigma**2) * t + self.sigma * W_t)

    def exact_mean(self, t: float, x0: float) -> float:
        """E[S_t] = S_0 * exp(mu * t)."""
        return x0 * math.exp(self.mu * t)


@dataclass
class OrnsteinUhlenbeck:
    """OU process: dX_t = theta*(mu - X_t) dt + sigma dW_t."""

    theta: float = 1.0
    mu: float = 0.0
    sigma: float = 0.3

    def drift(self, t: float, x: Tensor) -> Tensor:
        return self.theta * (self.mu - x)

    def diffusion(self, t: float, x: Tensor) -> Tensor:
        return torch.full_like(x, self.sigma)

    def diffusion_deriv(self, t: float, x: Tensor) -> Tensor:
        return torch.zeros_like(x)

    def exact_mean(self, t: float, x0: float) -> float:
        """E[X_t | X_0] = mu + (X_0 - mu) * exp(-theta * t)."""
        return self.mu + (x0 - self.mu) * math.exp(-self.theta * t)


@dataclass
class VasicekModel:
    """Vasicek: dr_t = a*(b - r_t) dt + sigma dW_t."""

    a: float = 0.5
    b: float = 0.05
    sigma: float = 0.01

    def drift(self, t: float, x: Tensor) -> Tensor:
        return self.a * (self.b - x)

    def diffusion(self, t: float, x: Tensor) -> Tensor:
        return torch.full_like(x, self.sigma)

    def diffusion_deriv(self, t: float, x: Tensor) -> Tensor:
        return torch.zeros_like(x)
