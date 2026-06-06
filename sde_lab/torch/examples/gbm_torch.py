"""
Example: GBM simulation with PyTorch, comparing EM and Milstein.
"""

import torch

from sdetorch.brownian import BrownianMotion
from sdetorch.solvers import euler_maruyama, milstein
from sdetorch.models import GeometricBrownianMotion


def main() -> None:
    mu, sigma, S0, T = 0.05, 0.3, 100.0, 1.0
    n_steps, n_paths, seed = 200, 10000, 42

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    gbm = GeometricBrownianMotion(mu=mu, sigma=sigma)
    bm = BrownianMotion(t_end=T, n_steps=n_steps, n_paths=n_paths, generator=gen)
    dW = bm.sample_increments()
    # Build W_T from the same dW for pathwise consistency
    W_T = dW.sum(dim=1)

    S_em = euler_maruyama(gbm.drift, gbm.diffusion, S0, bm.t, dW)
    S_mil = milstein(gbm.drift, gbm.diffusion, gbm.diffusion_deriv, S0, bm.t, dW)
    S_exact = gbm.exact_solution(T, S0, W_T)

    print(f"PyTorch GBM: mu={mu}, sigma={sigma}, S0={S0}, T={T}")
    print(f"  Device: {dW.device}, dtype: {dW.dtype}")
    print(f"  E[S(T)] exact = {gbm.exact_mean(T, S0):.4f}")
    print(f"  E[S(T)] EM    = {S_em[:, -1].mean().item():.4f}")
    print(f"  E[S(T)] Mil   = {S_mil[:, -1].mean().item():.4f}")
    print(f"  Mean |err| EM      = {(S_em[:, -1] - S_exact).abs().mean().item():.4f}")
    print(f"  Mean |err| Milstein = {(S_mil[:, -1] - S_exact).abs().mean().item():.4f}")


if __name__ == "__main__":
    main()
