"""Tests for convergence diagnostics."""

import numpy as np
import pytest

from sdelab.models import GeometricBrownianMotion, OrnsteinUhlenbeck
from sdelab.diagnostics import strong_convergence, weak_convergence, fit_convergence_order


SEED = 77777


class TestStrongConvergence:
    def test_em_strong_order_gbm(self):
        """Euler-Maruyama should have strong order ~0.5 on GBM."""
        gbm = GeometricBrownianMotion(mu=0.05, sigma=0.2)
        x0 = 100.0
        T = 1.0
        dt_values = [0.04, 0.02, 0.01, 0.005]
        exact_fn = lambda W_T: gbm.exact_solution(T, x0, W_T)

        dt_arr, errors = strong_convergence(
            gbm.drift, gbm.diffusion,
            x0=x0, T=T,
            dt_values=dt_values,
            n_paths=2000,
            rng=np.random.default_rng(SEED),
            solver="euler_maruyama",
            exact_terminal=exact_fn,
        )

        order, _ = fit_convergence_order(dt_arr, errors)
        # Should be approximately 0.5
        assert 0.3 < order < 0.8, f"Strong order = {order}, expected ~0.5"

    def test_milstein_strong_order_gbm(self):
        """Milstein should have strong order ~1.0 on GBM."""
        gbm = GeometricBrownianMotion(mu=0.05, sigma=0.2)
        x0 = 100.0
        T = 1.0
        dt_values = [0.04, 0.02, 0.01, 0.005]
        exact_fn = lambda W_T: gbm.exact_solution(T, x0, W_T)

        dt_arr, errors = strong_convergence(
            gbm.drift, gbm.diffusion,
            x0=x0, T=T,
            dt_values=dt_values,
            n_paths=2000,
            rng=np.random.default_rng(SEED),
            solver="milstein",
            g_prime=gbm.diffusion_deriv,
            exact_terminal=exact_fn,
        )

        order, _ = fit_convergence_order(dt_arr, errors)
        # Should be approximately 1.0
        assert 0.7 < order < 1.4, f"Strong order = {order}, expected ~1.0"

    def test_errors_decrease_with_dt(self):
        gbm = GeometricBrownianMotion(mu=0.05, sigma=0.2)
        x0 = 100.0
        T = 1.0
        dt_values = [0.04, 0.02, 0.01]
        exact_fn = lambda W_T: gbm.exact_solution(T, x0, W_T)

        _, errors = strong_convergence(
            gbm.drift, gbm.diffusion,
            x0=x0, T=T,
            dt_values=dt_values,
            n_paths=1000,
            rng=np.random.default_rng(SEED),
            exact_terminal=exact_fn,
        )

        # Errors should be decreasing
        for i in range(len(errors) - 1):
            assert errors[i] > errors[i + 1], (
                f"Error did not decrease: errors[{i}]={errors[i]} <= errors[{i+1}]={errors[i+1]}"
            )


class TestWeakConvergence:
    def test_em_weak_on_gbm(self):
        """Euler-Maruyama should have weak order ~1.0 on GBM."""
        gbm = GeometricBrownianMotion(mu=0.05, sigma=0.2)
        T = 1.0
        x0 = 100.0
        dt_values = [0.1, 0.05, 0.025, 0.0125]

        dt_arr, errors = weak_convergence(
            gbm.drift, gbm.diffusion,
            x0=x0, T=T,
            dt_values=dt_values,
            exact_mean=gbm.exact_mean(T, x0),
            n_paths=50000,
            rng=np.random.default_rng(SEED),
        )

        order, _ = fit_convergence_order(dt_arr, errors)
        # Weak order should be ~1.0
        assert 0.5 < order < 1.8, f"Weak order = {order}, expected ~1.0"


class TestFitConvergenceOrder:
    def test_known_slope(self):
        """Fitting log(C * dt^0.5) should give order ~0.5."""
        dt = np.array([0.1, 0.05, 0.025, 0.0125])
        C = 2.0
        errors = C * dt**0.5
        order, _ = fit_convergence_order(dt, errors)
        np.testing.assert_allclose(order, 0.5, atol=1e-10)

    def test_order_one(self):
        dt = np.array([0.1, 0.05, 0.025, 0.0125])
        C = 1.5
        errors = C * dt**1.0
        order, _ = fit_convergence_order(dt, errors)
        np.testing.assert_allclose(order, 1.0, atol=1e-10)
