"""
Example: Strong and weak convergence analysis.

Demonstrates that:
    - Euler-Maruyama has strong order 0.5 and weak order 1.0
    - Milstein has strong order 1.0 and weak order 1.0
"""

import numpy as np

from sdelab.models import GeometricBrownianMotion
from sdelab.diagnostics import strong_convergence, weak_convergence, fit_convergence_order


def main() -> None:
    gbm = GeometricBrownianMotion(mu=0.05, sigma=0.2)
    x0 = 100.0
    T = 1.0
    dt_values = [0.04, 0.02, 0.01, 0.005]
    seed = 42
    rng = np.random.default_rng(seed)

    print("=" * 60)
    print("Strong Convergence Analysis (GBM)")
    print("=" * 60)

    # Euler-Maruyama
    exact_fn = lambda W_T: gbm.exact_solution(T, x0, W_T)
    dt_arr, errors_em = strong_convergence(
        gbm.drift, gbm.diffusion,
        x0=x0, T=T, dt_values=dt_values,
        n_paths=5000, rng=np.random.default_rng(seed),
        solver="euler_maruyama",
        exact_terminal=exact_fn,
    )
    order_em, _ = fit_convergence_order(dt_arr, errors_em)

    print("\nEuler-Maruyama:")
    for dt, err in zip(dt_arr, errors_em):
        print(f"  dt = {dt:.4f}  |  E[|error|] = {err:.6f}")
    print(f"  Fitted strong order: {order_em:.3f} (expected 0.5)")

    # Milstein
    dt_arr, errors_mil = strong_convergence(
        gbm.drift, gbm.diffusion,
        x0=x0, T=T, dt_values=dt_values,
        n_paths=5000, rng=np.random.default_rng(seed),
        solver="milstein",
        g_prime=gbm.diffusion_deriv,
        exact_terminal=exact_fn,
    )
    order_mil, _ = fit_convergence_order(dt_arr, errors_mil)

    print("\nMilstein:")
    for dt, err in zip(dt_arr, errors_mil):
        print(f"  dt = {dt:.4f}  |  E[|error|] = {err:.6f}")
    print(f"  Fitted strong order: {order_mil:.3f} (expected 1.0)")

    print()
    print("=" * 60)
    print("Weak Convergence Analysis (GBM)")
    print("=" * 60)

    dt_values_weak = [0.1, 0.05, 0.025, 0.0125]
    exact_mean = gbm.exact_mean(T, x0)

    dt_arr, errors_weak = weak_convergence(
        gbm.drift, gbm.diffusion,
        x0=x0, T=T, dt_values=dt_values_weak,
        exact_mean=exact_mean,
        n_paths=100000, rng=np.random.default_rng(seed),
    )
    order_weak, _ = fit_convergence_order(dt_arr, errors_weak)

    print("\nEuler-Maruyama:")
    for dt, err in zip(dt_arr, errors_weak):
        print(f"  dt = {dt:.6f}  |  |E[X_N] - exact| = {err:.6f}")
    print(f"  Fitted weak order: {order_weak:.3f} (expected 1.0)")

    # Optional plotting
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Strong convergence
        axes[0].loglog(dt_arr, errors_em, "o-", label=f"EM (order {order_em:.2f})")
        axes[0].loglog(dt_arr, errors_mil, "s-", label=f"Milstein (order {order_mil:.2f})")
        # Reference slopes
        C = errors_em[0] / dt_arr[0] ** 0.5
        axes[0].loglog(dt_arr, C * np.array(dt_arr) ** 0.5, "--", alpha=0.5, label="slope 0.5")
        C = errors_mil[0] / dt_arr[0] ** 1.0
        axes[0].loglog(dt_arr, C * np.array(dt_arr) ** 1.0, "--", alpha=0.5, label="slope 1.0")
        axes[0].set_xlabel("dt")
        axes[0].set_ylabel("Mean |error|")
        axes[0].set_title("Strong Convergence")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3, which="both")

        # Weak convergence
        axes[1].loglog(dt_arr, errors_weak, "o-", label=f"EM (order {order_weak:.2f})")
        C = errors_weak[0] / dt_arr[0] ** 1.0
        axes[1].loglog(dt_arr, C * np.array(dt_arr) ** 1.0, "--", alpha=0.5, label="slope 1.0")
        axes[1].set_xlabel("dt")
        axes[1].set_ylabel("|E[X_N] - exact|")
        axes[1].set_title("Weak Convergence")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3, which="both")

        plt.tight_layout()
        plt.savefig("convergence.png", dpi=150)
        print("\nPlot saved to convergence.png")
    except ImportError:
        print("matplotlib not installed, skipping plot")


if __name__ == "__main__":
    main()
