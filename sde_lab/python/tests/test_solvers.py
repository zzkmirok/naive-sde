"""Tests for SDE solvers (Euler-Maruyama and Milstein)."""

import numpy as np
import pytest

from sdelab.brownian import BrownianMotion
from sdelab.solvers import euler_maruyama, milstein
from sdelab.models import GeometricBrownianMotion, OrnsteinUhlenbeck


SEED = 54321


class TestEulerMaruyama:
    """Tests for the Euler-Maruyama solver."""

    def test_deterministic_ode(self):
        """With zero diffusion, EM reduces to Euler's method for dX=X dt."""
        f = lambda t, x: x  # dX = X dt => X(t) = X(0)*exp(t)
        g = lambda t, x: np.zeros_like(x)
        x0 = 1.0
        n_steps = 10000
        T = 1.0
        bm = BrownianMotion(t_end=T, n_steps=n_steps, n_paths=1, rng=np.random.default_rng(SEED))
        dW = np.zeros((1, n_steps))  # no noise

        X = euler_maruyama(f, g, x0, bm.t, dW)
        # Euler method for dX=X dt converges to exp(1)
        np.testing.assert_allclose(X[0, -1], np.exp(1.0), rtol=1e-3)

    def test_output_shape(self):
        f = lambda t, x: np.zeros_like(x)
        g = lambda t, x: np.ones_like(x)
        n_paths, n_steps = 10, 50
        bm = BrownianMotion(n_steps=n_steps, n_paths=n_paths, rng=np.random.default_rng(SEED))
        dW = bm.sample_increments()
        X = euler_maruyama(f, g, 0.0, bm.t, dW)
        assert X.shape == (n_paths, n_steps + 1)

    def test_initial_condition(self):
        f = lambda t, x: np.zeros_like(x)
        g = lambda t, x: np.zeros_like(x)
        x0 = 3.14
        bm = BrownianMotion(n_paths=5, rng=np.random.default_rng(SEED))
        dW = np.zeros((5, bm.n_steps))
        X = euler_maruyama(f, g, x0, bm.t, dW)
        np.testing.assert_array_equal(X[:, 0], x0)
        # With zero drift and diffusion, X stays at x0
        np.testing.assert_array_almost_equal(X, x0)

    def test_gbm_mean(self):
        """Euler-Maruyama on GBM should approximate E[S_T] = S_0 * exp(mu*T)."""
        gbm = GeometricBrownianMotion(mu=0.05, sigma=0.2)
        x0 = 100.0
        T = 1.0
        n_paths = 20000
        n_steps = 500
        bm = BrownianMotion(t_end=T, n_steps=n_steps, n_paths=n_paths, rng=np.random.default_rng(SEED))
        dW = bm.sample_increments()

        X = euler_maruyama(gbm.drift, gbm.diffusion, x0, bm.t, dW)
        sample_mean = np.mean(X[:, -1])
        exact_mean = gbm.exact_mean(T, x0)

        np.testing.assert_allclose(sample_mean, exact_mean, rtol=0.02)

    def test_ou_mean_reversion(self):
        """OU process should revert toward the long-term mean."""
        ou = OrnsteinUhlenbeck(theta=2.0, mu=1.0, sigma=0.3)
        x0 = 5.0  # start far from mu=1.0
        T = 3.0
        n_paths = 10000
        n_steps = 1000
        bm = BrownianMotion(t_end=T, n_steps=n_steps, n_paths=n_paths, rng=np.random.default_rng(SEED))
        dW = bm.sample_increments()

        X = euler_maruyama(ou.drift, ou.diffusion, x0, bm.t, dW)
        sample_mean = np.mean(X[:, -1])
        exact_mean = ou.exact_mean(T, x0)

        np.testing.assert_allclose(sample_mean, exact_mean, rtol=0.05)


class TestMilstein:
    """Tests for the Milstein solver."""

    def test_additive_noise_matches_em(self):
        """For additive noise (g' = 0), Milstein should equal Euler-Maruyama."""
        ou = OrnsteinUhlenbeck(theta=1.0, mu=0.0, sigma=0.5)
        x0 = 1.0
        bm = BrownianMotion(n_steps=100, n_paths=10, rng=np.random.default_rng(SEED))
        dW = bm.sample_increments()

        X_em = euler_maruyama(ou.drift, ou.diffusion, x0, bm.t, dW)
        X_mil = milstein(ou.drift, ou.diffusion, ou.diffusion_deriv, x0, bm.t, dW)

        np.testing.assert_array_almost_equal(X_em, X_mil)

    def test_gbm_mean(self):
        """Milstein on GBM should approximate E[S_T]."""
        gbm = GeometricBrownianMotion(mu=0.05, sigma=0.2)
        x0 = 100.0
        T = 1.0
        n_paths = 20000
        n_steps = 500
        bm = BrownianMotion(t_end=T, n_steps=n_steps, n_paths=n_paths, rng=np.random.default_rng(SEED))
        dW = bm.sample_increments()

        X = milstein(gbm.drift, gbm.diffusion, gbm.diffusion_deriv, x0, bm.t, dW)
        sample_mean = np.mean(X[:, -1])
        exact_mean = gbm.exact_mean(T, x0)

        np.testing.assert_allclose(sample_mean, exact_mean, rtol=0.02)

    def test_gbm_exact_pathwise(self):
        """Milstein paths for GBM should be closer to exact than EM."""
        gbm = GeometricBrownianMotion(mu=0.05, sigma=0.3)
        x0 = 100.0
        T = 1.0
        n_paths = 1000
        n_steps = 50  # coarse grid to see the difference
        bm = BrownianMotion(t_end=T, n_steps=n_steps, n_paths=n_paths, rng=np.random.default_rng(SEED))
        dW = bm.sample_increments()
        # Build W from the same dW to ensure pathwise consistency
        W_T = np.sum(dW, axis=1)

        X_em = euler_maruyama(gbm.drift, gbm.diffusion, x0, bm.t, dW)
        X_mil = milstein(gbm.drift, gbm.diffusion, gbm.diffusion_deriv, x0, bm.t, dW)
        X_exact = gbm.exact_solution(T, x0, W_T)

        err_em = np.mean(np.abs(X_em[:, -1] - X_exact))
        err_mil = np.mean(np.abs(X_mil[:, -1] - X_exact))

        # Milstein should have smaller error than EM on multiplicative noise
        assert err_mil < err_em, f"Milstein error {err_mil} >= EM error {err_em}"

    def test_output_shape(self):
        f = lambda t, x: np.zeros_like(x)
        g = lambda t, x: np.ones_like(x)
        gp = lambda t, x: np.zeros_like(x)
        n_paths, n_steps = 10, 50
        bm = BrownianMotion(n_steps=n_steps, n_paths=n_paths, rng=np.random.default_rng(SEED))
        dW = bm.sample_increments()
        X = milstein(f, g, gp, 0.0, bm.t, dW)
        assert X.shape == (n_paths, n_steps + 1)
