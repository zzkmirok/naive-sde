#include <iostream>
#include <iomanip>
#include <cmath>
#include <numeric>
#include <vector>
#include "sdelab/brownian.hpp"
#include "sdelab/solvers.hpp"
#include "sdelab/models.hpp"

int main() {
    double mu = 0.05, sigma = 0.3, S0 = 100.0, T = 1.0;
    int n_steps = 200;
    int n_paths = 10000;
    unsigned int seed = 42;

    sdelab::GeometricBrownianMotion gbm(mu, sigma);

    // Simulate many paths
    double sum_em = 0.0, sum_mil = 0.0, sum_exact = 0.0;
    double sum_err_em = 0.0, sum_err_mil = 0.0;

    for (int p = 0; p < n_paths; ++p) {
        sdelab::BrownianMotion bm(0.0, T, n_steps, seed + p);
        auto dW = bm.sample_increments();
        auto W = bm.sample_path();

        auto f = [&](double t, double x) { return gbm.drift(t, x); };
        auto g = [&](double t, double x) { return gbm.diffusion(t, x); };
        auto gp = [&](double t, double x) { return gbm.diffusion_deriv(t, x); };

        auto S_em = sdelab::euler_maruyama(f, g, S0, bm.t(), dW);
        auto S_mil = sdelab::milstein(f, g, gp, S0, bm.t(), dW);
        double S_exact = gbm.exact_solution(T, S0, W.back());

        sum_em += S_em.back();
        sum_mil += S_mil.back();
        sum_exact += S_exact;
        sum_err_em += std::abs(S_em.back() - S_exact);
        sum_err_mil += std::abs(S_mil.back() - S_exact);
    }

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Geometric Brownian Motion\n";
    std::cout << "  mu=" << mu << ", sigma=" << sigma << ", S0=" << S0 << ", T=" << T << "\n";
    std::cout << "  n_paths=" << n_paths << ", n_steps=" << n_steps << "\n\n";
    std::cout << "E[S(T)] exact    = " << gbm.exact_mean(T, S0) << "\n";
    std::cout << "E[S(T)] EM       = " << sum_em / n_paths << "\n";
    std::cout << "E[S(T)] Milstein = " << sum_mil / n_paths << "\n\n";
    std::cout << "Mean |error| EM      = " << sum_err_em / n_paths << "\n";
    std::cout << "Mean |error| Milstein = " << sum_err_mil / n_paths << "\n";

    return 0;
}
