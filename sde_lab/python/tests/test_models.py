"""Tests for SDE model definitions."""

import numpy as np
import pytest

from sdelab.brownian import BrownianMotion
from sdelab.solvers import euler_maruyama
from sdelab.models import (
    BrownianMotionSDE,
    GeometricBrownianMotion,
    OrnsteinUhlenbeck,
    VasicekModel,
)


SEED = 99999


class TestBrownianMotionSDE:
    def test_exact_mean(self):
        model = BrownianMotionSDE(mu=0.5, sigma=1.0)
        assert model.exact_mean(2.0, 1.0) == pytest.approx(2.0)

    def test_exact_var(self):
        model = BrownianMotionSDE(mu=0.0, sigma=2.0)
        assert model.exact_var(3.0) == pytest.approx(12.0)

    def test_sample_mean(self):
        model = BrownianMotionSDE(mu=1.0, sigma=0.5)
        x0 = 0.0
        T = 1.0
        n_paths = 20000
        bm = BrownianMotion(t_end=T, n_steps=200, n_paths=n_paths, rng=np.random.default_rng(SEED))
        dW = bm.sample_increments()
        X = euler_maruyama(model.drift, model.diffusion, x0, bm.t, dW)
        np.testing.assert_allclose(np.mean(X[:, -1]), model.exact_mean(T, x0), atol=0.05)


class TestGeometricBrownianMotion:
    def test_exact_mean(self):
        gbm = GeometricBrownianMotion(mu=0.1, sigma=0.2)
        expected = 100 * np.exp(0.1 * 1.0)
        assert gbm.exact_mean(1.0, 100.0) == pytest.approx(expected)

    def test_exact_solution_at_t0(self):
        gbm = GeometricBrownianMotion(mu=0.1, sigma=0.2)
        W_0 = np.array([0.0])
        result = gbm.exact_solution(0.0, 100.0, W_0)
        np.testing.assert_allclose(result, 100.0)

    def test_sample_variance(self):
        gbm = GeometricBrownianMotion(mu=0.05, sigma=0.3)
        x0 = 100.0
        T = 1.0
        n_paths = 30000
        bm = BrownianMotion(t_end=T, n_steps=500, n_paths=n_paths, rng=np.random.default_rng(SEED))
        W = bm.sample_paths()
        S_T = gbm.exact_solution(T, x0, W[:, -1])
        np.testing.assert_allclose(np.var(S_T), gbm.exact_var(T, x0), rtol=0.1)


class TestOrnsteinUhlenbeck:
    def test_exact_mean_at_equilibrium(self):
        ou = OrnsteinUhlenbeck(theta=1.0, mu=2.0, sigma=0.5)
        # Starting at mu, mean stays at mu
        assert ou.exact_mean(10.0, 2.0) == pytest.approx(2.0)

    def test_exact_mean_decay(self):
        ou = OrnsteinUhlenbeck(theta=1.0, mu=0.0, sigma=0.5)
        # Starting at 1.0, should decay toward 0
        mean_t = ou.exact_mean(5.0, 1.0)
        assert abs(mean_t) < 0.01

    def test_stationary_variance(self):
        ou = OrnsteinUhlenbeck(theta=2.0, mu=0.0, sigma=1.0)
        # Stationary variance = sigma^2 / (2*theta) = 0.25
        var_inf = ou.exact_var(100.0)
        np.testing.assert_allclose(var_inf, 0.25, atol=1e-6)

    def test_sample_statistics(self):
        ou = OrnsteinUhlenbeck(theta=1.0, mu=0.0, sigma=0.5)
        x0 = 3.0
        T = 2.0
        n_paths = 20000
        bm = BrownianMotion(t_end=T, n_steps=500, n_paths=n_paths, rng=np.random.default_rng(SEED))
        dW = bm.sample_increments()
        X = euler_maruyama(ou.drift, ou.diffusion, x0, bm.t, dW)
        np.testing.assert_allclose(np.mean(X[:, -1]), ou.exact_mean(T, x0), atol=0.05)
        np.testing.assert_allclose(np.var(X[:, -1]), ou.exact_var(T), rtol=0.1)


class TestVasicekModel:
    def test_exact_mean(self):
        v = VasicekModel(a=0.5, b=0.05, sigma=0.01)
        x0 = 0.03
        T = 2.0
        expected = 0.05 + (0.03 - 0.05) * np.exp(-0.5 * 2.0)
        assert v.exact_mean(T, x0) == pytest.approx(expected)

    def test_exact_var(self):
        v = VasicekModel(a=0.5, b=0.05, sigma=0.01)
        T = 2.0
        expected = (0.01**2 / (2 * 0.5)) * (1 - np.exp(-2 * 0.5 * 2.0))
        assert v.exact_var(T) == pytest.approx(expected)

    def test_equivalent_to_ou(self):
        """Vasicek with (a, b, sigma) should match OU with (theta=a, mu=b, sigma)."""
        a, b, sigma = 0.8, 0.04, 0.02
        v = VasicekModel(a=a, b=b, sigma=sigma)
        ou = OrnsteinUhlenbeck(theta=a, mu=b, sigma=sigma)
        x0 = 0.06
        T = 3.0

        assert v.exact_mean(T, x0) == pytest.approx(ou.exact_mean(T, x0))
        assert v.exact_var(T) == pytest.approx(ou.exact_var(T))

        x = np.array([0.01, 0.05, 0.10])
        np.testing.assert_array_almost_equal(v.drift(0.0, x), ou.drift(0.0, x))
        np.testing.assert_array_almost_equal(v.diffusion(0.0, x), ou.diffusion(0.0, x))
