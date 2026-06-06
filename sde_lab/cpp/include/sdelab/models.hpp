#pragma once

/**
 * @file models.hpp
 * @brief Standard SDE model definitions.
 *
 * Each model provides drift, diffusion, and diffusion_deriv as
 * std::function<double(double, double)> compatible callables.
 *
 * Models:
 *   - GeometricBrownianMotion: dS = mu*S dt + sigma*S dW
 *   - OrnsteinUhlenbeck:       dX = theta*(mu - X) dt + sigma dW
 *   - Vasicek:                 dr = a*(b - r) dt + sigma dW
 */

#include <cmath>

namespace sdelab {

/**
 * @brief Geometric Brownian Motion.
 *
 * dS_t = mu * S_t dt + sigma * S_t dW_t
 *
 * Exact solution: S_t = S_0 * exp((mu - sigma^2/2)*t + sigma*W_t)
 */
struct GeometricBrownianMotion {
    double mu;
    double sigma;

    GeometricBrownianMotion(double mu = 0.05, double sigma = 0.2)
        : mu(mu), sigma(sigma) {}

    double drift(double /*t*/, double x) const { return mu * x; }
    double diffusion(double /*t*/, double x) const { return sigma * x; }
    double diffusion_deriv(double /*t*/, double /*x*/) const { return sigma; }

    /// Exact solution at time t given W_t.
    double exact_solution(double t, double x0, double W_t) const {
        return x0 * std::exp((mu - 0.5 * sigma * sigma) * t + sigma * W_t);
    }

    /// E[S_t] = S_0 * exp(mu * t).
    double exact_mean(double t, double x0) const {
        return x0 * std::exp(mu * t);
    }
};

/**
 * @brief Ornstein-Uhlenbeck process.
 *
 * dX_t = theta * (mu - X_t) dt + sigma dW_t
 *
 * Mean-reverting with additive noise.
 */
struct OrnsteinUhlenbeck {
    double theta;
    double mu;
    double sigma;

    OrnsteinUhlenbeck(double theta = 1.0, double mu = 0.0, double sigma = 0.3)
        : theta(theta), mu(mu), sigma(sigma) {}

    double drift(double /*t*/, double x) const { return theta * (mu - x); }
    double diffusion(double /*t*/, double /*x*/) const { return sigma; }
    double diffusion_deriv(double /*t*/, double /*x*/) const { return 0.0; }

    /// E[X_t | X_0] = mu + (X_0 - mu) * exp(-theta * t).
    double exact_mean(double t, double x0) const {
        return mu + (x0 - mu) * std::exp(-theta * t);
    }

    /// Var[X_t] = (sigma^2 / (2*theta)) * (1 - exp(-2*theta*t)).
    double exact_var(double t) const {
        return (sigma * sigma / (2 * theta)) * (1 - std::exp(-2 * theta * t));
    }
};

/**
 * @brief Vasicek interest rate model.
 *
 * dr_t = a * (b - r_t) dt + sigma dW_t
 *
 * Equivalent to OU with theta=a, mu=b.
 */
struct VasicekModel {
    double a;
    double b;
    double sigma;

    VasicekModel(double a = 0.5, double b = 0.05, double sigma = 0.01)
        : a(a), b(b), sigma(sigma) {}

    double drift(double /*t*/, double x) const { return a * (b - x); }
    double diffusion(double /*t*/, double /*x*/) const { return sigma; }
    double diffusion_deriv(double /*t*/, double /*x*/) const { return 0.0; }

    double exact_mean(double t, double x0) const {
        return b + (x0 - b) * std::exp(-a * t);
    }

    double exact_var(double t) const {
        return (sigma * sigma / (2 * a)) * (1 - std::exp(-2 * a * t));
    }
};

} // namespace sdelab
