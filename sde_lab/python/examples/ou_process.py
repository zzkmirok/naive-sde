"""
Example: Ornstein-Uhlenbeck process — mean reversion.

Simulates:
    dX_t = theta * (mu - X_t) dt + sigma * dW_t

Starting far from the long-term mean, the process reverts to mu.
"""

import numpy as np

from sdelab.brownian import BrownianMotion
from sdelab.solvers import euler_maruyama
from sdelab.models import OrnsteinUhlenbeck


def main() -> None:
    theta = 2.0
    mu = 1.0
    sigma = 0.5
    x0 = 5.0
    T = 4.0
    n_steps = 1000
    n_paths = 10000
    seed = 42
    rng = np.random.default_rng(seed)

    ou = OrnsteinUhlenbeck(theta=theta, mu=mu, sigma=sigma)
    bm = BrownianMotion(t_end=T, n_steps=n_steps, n_paths=n_paths, rng=rng)
    dW = bm.sample_increments()

    X = euler_maruyama(ou.drift, ou.diffusion, x0, bm.t, dW)

    print("Ornstein-Uhlenbeck Process")
    print(f"  theta={theta}, mu={mu}, sigma={sigma}, x0={x0}")
    print(f"  n_paths={n_paths}, T={T}")
    print()

    # Check mean and variance at several times
    check_times = [0.5, 1.0, 2.0, 4.0]
    for t_check in check_times:
        idx = int(t_check / bm.dt)
        sample_mean = np.mean(X[:, idx])
        sample_var = np.var(X[:, idx])
        exact_m = ou.exact_mean(t_check, x0)
        exact_v = ou.exact_var(t_check)
        print(f"  t={t_check:.1f}: E[X]={sample_mean:.4f} (exact {exact_m:.4f}), "
              f"Var[X]={sample_var:.4f} (exact {exact_v:.4f})")

    # Optional plotting
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Sample paths
        n_show = 10
        for i in range(n_show):
            axes[0].plot(bm.t, X[i, :], alpha=0.5, linewidth=0.8)
        axes[0].axhline(mu, color="red", linestyle="--", label=f"μ = {mu}")
        axes[0].set_xlabel("Time t")
        axes[0].set_ylabel("X(t)")
        axes[0].set_title("OU Process Sample Paths")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Mean trajectory vs exact
        sample_means = np.mean(X, axis=0)
        exact_means = [ou.exact_mean(t, x0) for t in bm.t]
        axes[1].plot(bm.t, sample_means, label="Sample mean", linewidth=2)
        axes[1].plot(bm.t, exact_means, "--", label="Exact mean", linewidth=2)
        axes[1].axhline(mu, color="red", linestyle=":", alpha=0.5)
        axes[1].set_xlabel("Time t")
        axes[1].set_ylabel("E[X(t)]")
        axes[1].set_title("Mean Reversion")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("ou_process.png", dpi=150)
        print("Plot saved to ou_process.png")
    except ImportError:
        print("matplotlib not installed, skipping plot")


if __name__ == "__main__":
    main()
