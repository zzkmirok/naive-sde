#pragma once

/**
 * @file solvers.hpp
 * @brief SDE solvers: Euler-Maruyama and Milstein.
 *
 * Euler-Maruyama:
 *   X_{n+1} = X_n + f(t_n, X_n)*dt + g(t_n, X_n)*dW_n
 *   Strong order 0.5
 *
 * Milstein (scalar noise):
 *   X_{n+1} = X_n + f(t_n, X_n)*dt + g(t_n, X_n)*dW_n
 *             + 0.5 * g * g' * (dW_n^2 - dt)
 *   Strong order 1.0
 */

#include <functional>
#include <vector>

namespace sdelab {

using DriftFn     = std::function<double(double, double)>;
using DiffusionFn = std::function<double(double, double)>;

/**
 * @brief Euler-Maruyama solver.
 * @param f     Drift f(t, x).
 * @param g     Diffusion g(t, x).
 * @param x0    Initial condition.
 * @param t     Time grid (size n_steps + 1).
 * @param dW    Brownian increments (size n_steps).
 * @return Solution path X (size n_steps + 1).
 */
inline std::vector<double> euler_maruyama(
    const DriftFn& f,
    const DiffusionFn& g,
    double x0,
    const std::vector<double>& t,
    const std::vector<double>& dW)
{
    int n = static_cast<int>(dW.size());
    std::vector<double> X(n + 1);
    X[0] = x0;

    for (int i = 0; i < n; ++i) {
        double dt = t[i + 1] - t[i];
        X[i + 1] = X[i] + f(t[i], X[i]) * dt + g(t[i], X[i]) * dW[i];
    }

    return X;
}

/**
 * @brief Milstein solver for scalar noise.
 * @param f       Drift f(t, x).
 * @param g       Diffusion g(t, x).
 * @param g_prime Derivative dg/dx(t, x).
 * @param x0      Initial condition.
 * @param t       Time grid.
 * @param dW      Brownian increments.
 * @return Solution path X.
 */
inline std::vector<double> milstein(
    const DriftFn& f,
    const DiffusionFn& g,
    const DiffusionFn& g_prime,
    double x0,
    const std::vector<double>& t,
    const std::vector<double>& dW)
{
    int n = static_cast<int>(dW.size());
    std::vector<double> X(n + 1);
    X[0] = x0;

    for (int i = 0; i < n; ++i) {
        double dt = t[i + 1] - t[i];
        double gv = g(t[i], X[i]);
        X[i + 1] = X[i]
                  + f(t[i], X[i]) * dt
                  + gv * dW[i]
                  + 0.5 * gv * g_prime(t[i], X[i]) * (dW[i] * dW[i] - dt);
    }

    return X;
}

} // namespace sdelab
