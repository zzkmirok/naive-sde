"""Tests for PyTorch SDE solvers."""

import torch
import pytest

from sdetorch.brownian import BrownianMotion
from sdetorch.solvers import euler_maruyama, milstein
from sdetorch.models import GeometricBrownianMotion, OrnsteinUhlenbeck


SEED = 54321


def _make_gen(seed: int = SEED) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return g


class TestEulerMaruyama:
    def test_deterministic_ode(self):
        """With zero noise, EM solves dX = X dt => X(t) = exp(t)."""
        f = lambda t, x: x
        g = lambda t, x: torch.zeros_like(x)
        n_steps = 10000
        T = 1.0
        bm = BrownianMotion(t_end=T, n_steps=n_steps, n_paths=1, generator=_make_gen())
        dW = torch.zeros(1, n_steps, dtype=torch.float64)

        X = euler_maruyama(f, g, 1.0, bm.t, dW)
        assert abs(X[0, -1].item() - torch.exp(torch.tensor(1.0)).item()) < 0.01

    def test_output_shape(self):
        f = lambda t, x: torch.zeros_like(x)
        g = lambda t, x: torch.ones_like(x)
        n_paths, n_steps = 10, 50
        bm = BrownianMotion(n_steps=n_steps, n_paths=n_paths, generator=_make_gen())
        dW = bm.sample_increments()
        X = euler_maruyama(f, g, 0.0, bm.t, dW)
        assert X.shape == (n_paths, n_steps + 1)

    def test_gbm_mean(self):
        """Euler-Maruyama on GBM: sample mean should approximate exact mean.

        Tests: E[S_T] = S_0 * exp(mu * T).
        """
        gbm = GeometricBrownianMotion(mu=0.05, sigma=0.2)
        x0 = 100.0
        T = 1.0
        n_paths = 20000
        n_steps = 500
        bm = BrownianMotion(t_end=T, n_steps=n_steps, n_paths=n_paths, generator=_make_gen())
        dW = bm.sample_increments()

        X = euler_maruyama(gbm.drift, gbm.diffusion, x0, bm.t, dW)
        sample_mean = X[:, -1].mean().item()
        exact_mean = gbm.exact_mean(T, x0)

        assert abs(sample_mean - exact_mean) / exact_mean < 0.03


class TestMilstein:
    def test_additive_noise_matches_em(self):
        """For additive noise (g' = 0), Milstein must equal Euler-Maruyama exactly."""
        ou = OrnsteinUhlenbeck(theta=1.0, mu=0.0, sigma=0.5)
        x0 = 1.0
        bm = BrownianMotion(n_steps=100, n_paths=10, generator=_make_gen())
        dW = bm.sample_increments()

        X_em = euler_maruyama(ou.drift, ou.diffusion, x0, bm.t, dW)
        X_mil = milstein(ou.drift, ou.diffusion, ou.diffusion_deriv, x0, bm.t, dW)

        assert torch.allclose(X_em, X_mil, atol=1e-12)

    def test_gbm_mean(self):
        """Milstein on GBM: sample mean should approximate exact mean."""
        gbm = GeometricBrownianMotion(mu=0.05, sigma=0.2)
        x0 = 100.0
        T = 1.0
        n_paths = 20000
        n_steps = 500
        bm = BrownianMotion(t_end=T, n_steps=n_steps, n_paths=n_paths, generator=_make_gen())
        dW = bm.sample_increments()

        X = milstein(gbm.drift, gbm.diffusion, gbm.diffusion_deriv, x0, bm.t, dW)
        sample_mean = X[:, -1].mean().item()
        exact_mean = gbm.exact_mean(T, x0)

        assert abs(sample_mean - exact_mean) / exact_mean < 0.03


class TestGradientFlow:
    """Verify that gradients flow through the solver to drift/diffusion parameters."""

    def test_em_gradient_through_drift(self):
        """Gradient of E[X_T] w.r.t. the drift parameter mu should be nonzero."""
        mu = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
        sigma = 0.2

        def drift(t: float, x: torch.Tensor) -> torch.Tensor:
            return mu * x

        def diffusion(t: float, x: torch.Tensor) -> torch.Tensor:
            return sigma * x

        x0 = 100.0
        n_paths, n_steps = 100, 50
        bm = BrownianMotion(t_end=1.0, n_steps=n_steps, n_paths=n_paths, generator=_make_gen())
        dW = bm.sample_increments()

        X = euler_maruyama(drift, diffusion, x0, bm.t, dW)
        loss = X[:, -1].mean()
        loss.backward()

        assert mu.grad is not None, "Gradient did not flow to drift parameter mu"
        assert mu.grad.item() != 0.0, "Gradient is zero — autograd graph is broken"

    def test_milstein_gradient_through_diffusion(self):
        """Gradient of E[X_T] w.r.t. the diffusion parameter sigma should be nonzero."""
        mu_val = 0.05
        sigma = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)

        def drift(t: float, x: torch.Tensor) -> torch.Tensor:
            return mu_val * x

        def diffusion(t: float, x: torch.Tensor) -> torch.Tensor:
            return sigma * x

        def diffusion_deriv(t: float, x: torch.Tensor) -> torch.Tensor:
            return sigma.expand_as(x)

        x0 = 100.0
        n_paths, n_steps = 100, 50
        bm = BrownianMotion(t_end=1.0, n_steps=n_steps, n_paths=n_paths, generator=_make_gen())
        dW = bm.sample_increments()

        X = milstein(drift, diffusion, diffusion_deriv, x0, bm.t, dW)
        loss = X[:, -1].mean()
        loss.backward()

        assert sigma.grad is not None, "Gradient did not flow to diffusion parameter sigma"
        assert sigma.grad.item() != 0.0, "Gradient is zero — autograd graph is broken"
