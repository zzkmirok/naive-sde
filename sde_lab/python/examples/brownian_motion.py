"""
Example: Brownian motion sample paths.

Generates and plots several Brownian motion paths to visualize
the properties of a Wiener process:
    - Starts at zero
    - Continuous but nowhere differentiable
    - Increments are independent and normally distributed
"""

import numpy as np

from sdelab.brownian import BrownianMotion


def main() -> None:
    # Parameters
    T = 1.0
    n_steps = 500
    n_paths = 5
    seed = 42
    rng = np.random.default_rng(seed)

    bm = BrownianMotion(t_end=T, n_steps=n_steps, n_paths=n_paths, rng=rng)
    W = bm.sample_paths()

    print(f"Brownian Motion: {n_paths} paths, T={T}, dt={bm.dt:.4f}")
    print(f"W shape: {W.shape}")
    print(f"W(0) = {W[:, 0]}")
    print(f"W(T) = {W[:, -1]}")
    print(f"E[W(T)] ≈ {np.mean(W[:, -1]):.4f} (exact: 0)")
    print(f"Var[W(T)] ≈ {np.var(W[:, -1]):.4f} (exact: {T})")

    # Optional plotting
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 5))
        for i in range(n_paths):
            ax.plot(bm.t, W[i, :], alpha=0.7, label=f"Path {i+1}")
        ax.set_xlabel("Time t")
        ax.set_ylabel("W(t)")
        ax.set_title("Standard Brownian Motion Sample Paths")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("brownian_paths.png", dpi=150)
        print("Plot saved to brownian_paths.png")
    except ImportError:
        print("matplotlib not installed, skipping plot")


if __name__ == "__main__":
    main()
