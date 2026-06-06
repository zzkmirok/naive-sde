"""
Example: Geometric Brownian Motion with Euler-Maruyama and Milstein.

Simulates GBM:
    dS_t = mu * S_t dt + sigma * S_t dW_t

Compares numerical paths against the exact solution:
    S_t = S_0 * exp((mu - sigma^2/2)*t + sigma*W_t)
"""

import numpy as np

from sdelab.brownian import BrownianMotion
from sdelab.solvers import euler_maruyama, milstein
from sdelab.models import GeometricBrownianMotion


def main() -> None:
    # Parameters
    mu = 0.05
    sigma = 0.3
    S0 = 100.0
    T = 1.0
    n_steps = 200
    n_paths = 10000
    seed = 42
    rng = np.random.default_rng(seed)

    gbm = GeometricBrownianMotion(mu=mu, sigma=sigma)
    bm = BrownianMotion(t_end=T, n_steps=n_steps, n_paths=n_paths, rng=rng)
    dW = bm.sample_increments()
    W = bm.sample_paths()

    # Solve with Euler-Maruyama
    S_em = euler_maruyama(gbm.drift, gbm.diffusion, S0, bm.t, dW)

    # Solve with Milstein
    S_mil = milstein(gbm.drift, gbm.diffusion, gbm.diffusion_deriv, S0, bm.t, dW)

    # Exact solution at terminal time
    S_exact = gbm.exact_solution(T, S0, W[:, -1])

    # Statistics
    exact_mean = gbm.exact_mean(T, S0)
    exact_var = gbm.exact_var(T, S0)

    print("Geometric Brownian Motion")
    print(f"  mu={mu}, sigma={sigma}, S0={S0}, T={T}")
    print(f"  n_paths={n_paths}, n_steps={n_steps}")
    print()
    print(f"Exact:   E[S(T)] = {exact_mean:.4f},  Var[S(T)] = {exact_var:.4f}")
    print(f"EM:      E[S(T)] ≈ {np.mean(S_em[:, -1]):.4f},  Var ≈ {np.var(S_em[:, -1]):.4f}")
    print(f"Milstein:E[S(T)] ≈ {np.mean(S_mil[:, -1]):.4f},  Var ≈ {np.var(S_mil[:, -1]):.4f}")
    print()

    # Pathwise errors
    err_em = np.mean(np.abs(S_em[:, -1] - S_exact))
    err_mil = np.mean(np.abs(S_mil[:, -1] - S_exact))
    print(f"Mean |error| at T:")
    print(f"  Euler-Maruyama: {err_em:.4f}")
    print(f"  Milstein:       {err_mil:.4f}")

    # Optional plotting
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Plot a few sample paths
        n_show = 5
        for i in range(n_show):
            axes[0].plot(bm.t, S_em[i, :], alpha=0.7)
        axes[0].set_xlabel("Time t")
        axes[0].set_ylabel("S(t)")
        axes[0].set_title("GBM Sample Paths (Euler-Maruyama)")
        axes[0].grid(True, alpha=0.3)

        # Histogram of terminal values
        axes[1].hist(S_exact, bins=60, alpha=0.4, density=True, label="Exact")
        axes[1].hist(S_em[:, -1], bins=60, alpha=0.4, density=True, label="EM")
        axes[1].hist(S_mil[:, -1], bins=60, alpha=0.4, density=True, label="Milstein")
        axes[1].set_xlabel("S(T)")
        axes[1].set_title("Terminal Distribution")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("gbm_comparison.png", dpi=150)
        print("Plot saved to gbm_comparison.png")
    except ImportError:
        print("matplotlib not installed, skipping plot")


if __name__ == "__main__":
    main()
