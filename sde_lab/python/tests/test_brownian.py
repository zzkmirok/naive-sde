"""Tests for Brownian motion generation."""

import numpy as np
import pytest

from sdelab.brownian import BrownianMotion


SEED = 12345


class TestBrownianMotion:
    """Tests for BrownianMotion class."""

    def test_initial_value_is_zero(self):
        bm = BrownianMotion(rng=np.random.default_rng(SEED))
        W = bm.sample_paths()
        np.testing.assert_array_equal(W[:, 0], 0.0)

    def test_shape(self):
        n_paths, n_steps = 50, 200
        bm = BrownianMotion(n_steps=n_steps, n_paths=n_paths, rng=np.random.default_rng(SEED))
        W = bm.sample_paths()
        assert W.shape == (n_paths, n_steps + 1)

    def test_increments_shape(self):
        n_paths, n_steps = 10, 100
        bm = BrownianMotion(n_steps=n_steps, n_paths=n_paths, rng=np.random.default_rng(SEED))
        dW = bm.sample_increments()
        assert dW.shape == (n_paths, n_steps)

    def test_increments_mean_is_approximately_zero(self):
        """E[dW] = 0."""
        bm = BrownianMotion(n_steps=1000, n_paths=5000, rng=np.random.default_rng(SEED))
        dW = bm.sample_increments()
        mean_dW = np.mean(dW)
        assert abs(mean_dW) < 0.01, f"Mean of increments = {mean_dW}, expected ~0"

    def test_increments_variance_is_dt(self):
        """Var[dW] = dt."""
        bm = BrownianMotion(n_steps=1000, n_paths=5000, rng=np.random.default_rng(SEED))
        dW = bm.sample_increments()
        var_dW = np.var(dW)
        np.testing.assert_allclose(var_dW, bm.dt, rtol=0.05)

    def test_terminal_distribution(self):
        """W(T) ~ N(0, T)."""
        T = 2.0
        n_paths = 10000
        bm = BrownianMotion(t_end=T, n_steps=500, n_paths=n_paths, rng=np.random.default_rng(SEED))
        W = bm.sample_paths()
        W_T = W[:, -1]

        np.testing.assert_allclose(np.mean(W_T), 0.0, atol=0.05)
        np.testing.assert_allclose(np.var(W_T), T, rtol=0.05)

    def test_reproducibility(self):
        """Same seed produces same paths."""
        bm1 = BrownianMotion(n_paths=5, rng=np.random.default_rng(SEED))
        bm2 = BrownianMotion(n_paths=5, rng=np.random.default_rng(SEED))
        W1 = bm1.sample_paths()
        W2 = bm2.sample_paths()
        np.testing.assert_array_equal(W1, W2)

    def test_different_seeds_give_different_paths(self):
        bm1 = BrownianMotion(n_paths=5, rng=np.random.default_rng(SEED))
        bm2 = BrownianMotion(n_paths=5, rng=np.random.default_rng(SEED + 1))
        W1 = bm1.sample_paths()
        W2 = bm2.sample_paths()
        assert not np.allclose(W1, W2)

    def test_time_grid(self):
        bm = BrownianMotion(t_start=0.0, t_end=1.0, n_steps=10, rng=np.random.default_rng(SEED))
        np.testing.assert_allclose(bm.t, np.linspace(0.0, 1.0, 11))
        np.testing.assert_allclose(bm.dt, 0.1)

    def test_invalid_parameters(self):
        rng = np.random.default_rng(SEED)
        with pytest.raises(ValueError):
            BrownianMotion(t_start=1.0, t_end=0.0, rng=rng)
        with pytest.raises(ValueError):
            BrownianMotion(n_steps=0, rng=rng)
        with pytest.raises(ValueError):
            BrownianMotion(n_paths=0, rng=rng)
