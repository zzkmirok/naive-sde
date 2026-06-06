"""Tests for PyTorch Brownian motion."""

import torch
import pytest

from sdetorch.brownian import BrownianMotion


SEED = 12345


def _make_gen(seed: int = SEED) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return g


class TestBrownianMotion:
    def test_initial_value_is_zero(self):
        bm = BrownianMotion(generator=_make_gen())
        W = bm.sample_paths()
        assert torch.all(W[:, 0] == 0.0)

    def test_shape(self):
        n_paths, n_steps = 50, 200
        bm = BrownianMotion(n_steps=n_steps, n_paths=n_paths, generator=_make_gen())
        W = bm.sample_paths()
        assert W.shape == (n_paths, n_steps + 1)

    def test_increments_mean_approximately_zero(self):
        bm = BrownianMotion(n_steps=1000, n_paths=5000, generator=_make_gen())
        dW = bm.sample_increments()
        mean_dW = dW.mean().item()
        assert abs(mean_dW) < 0.01

    def test_increments_variance_is_dt(self):
        bm = BrownianMotion(n_steps=1000, n_paths=5000, generator=_make_gen())
        dW = bm.sample_increments()
        var_dW = dW.var().item()
        assert abs(var_dW - bm.dt) / bm.dt < 0.05

    def test_terminal_distribution(self):
        T = 2.0
        n_paths = 10000
        bm = BrownianMotion(t_end=T, n_steps=500, n_paths=n_paths, generator=_make_gen())
        W = bm.sample_paths()
        W_T = W[:, -1]
        assert abs(W_T.mean().item()) < 0.1
        assert abs(W_T.var().item() - T) / T < 0.1

    def test_reproducibility(self):
        bm1 = BrownianMotion(n_paths=5, generator=_make_gen())
        bm2 = BrownianMotion(n_paths=5, generator=_make_gen())
        W1 = bm1.sample_paths()
        W2 = bm2.sample_paths()
        assert torch.allclose(W1, W2)

    def test_invalid_parameters(self):
        with pytest.raises(ValueError):
            BrownianMotion(t_start=1.0, t_end=0.0, generator=_make_gen())
        with pytest.raises(ValueError):
            BrownianMotion(n_steps=0, generator=_make_gen())
        with pytest.raises(ValueError):
            BrownianMotion(n_paths=0, generator=_make_gen())
