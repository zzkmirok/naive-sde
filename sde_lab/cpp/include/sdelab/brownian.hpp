#pragma once

/**
 * @file brownian.hpp
 * @brief Brownian motion (Wiener process) generation.
 *
 * A standard Brownian motion W_t satisfies:
 *   1. W_0 = 0
 *   2. Independent increments
 *   3. W_t - W_s ~ N(0, t - s) for 0 <= s < t
 *   4. Continuous paths (a.s.)
 *
 * Increments: dW_i = sqrt(dt) * Z_i, Z_i ~ N(0, 1)
 */

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace sdelab {

class BrownianMotion {
public:
    /**
     * @param t_start Start time.
     * @param t_end   End time.
     * @param n_steps Number of time steps.
     * @param seed    Random seed.
     */
    BrownianMotion(double t_start, double t_end, int n_steps, unsigned int seed = 42)
        : t_start_(t_start), t_end_(t_end), n_steps_(n_steps), gen_(seed)
    {
        if (t_end <= t_start) throw std::invalid_argument("t_end must be > t_start");
        if (n_steps < 1) throw std::invalid_argument("n_steps must be >= 1");

        dt_ = (t_end - t_start) / n_steps;
        t_.resize(n_steps + 1);
        for (int i = 0; i <= n_steps; ++i) {
            t_[i] = t_start + i * dt_;
        }
    }

    /// Time step size.
    double dt() const { return dt_; }

    /// Time grid.
    const std::vector<double>& t() const { return t_; }

    /// Number of time steps.
    int n_steps() const { return n_steps_; }

    /**
     * @brief Generate Brownian increments dW.
     * @return Vector of size n_steps, each ~ N(0, dt).
     */
    std::vector<double> sample_increments() {
        std::normal_distribution<double> dist(0.0, std::sqrt(dt_));
        std::vector<double> dW(n_steps_);
        for (int i = 0; i < n_steps_; ++i) {
            dW[i] = dist(gen_);
        }
        return dW;
    }

    /**
     * @brief Generate a full Brownian path W_t with W_0 = 0.
     * @return Vector of size n_steps + 1.
     */
    std::vector<double> sample_path() {
        auto dW = sample_increments();
        std::vector<double> W(n_steps_ + 1, 0.0);
        for (int i = 0; i < n_steps_; ++i) {
            W[i + 1] = W[i] + dW[i];
        }
        return W;
    }

private:
    double t_start_;
    double t_end_;
    int n_steps_;
    double dt_;
    std::vector<double> t_;
    std::mt19937 gen_;
};

} // namespace sdelab
