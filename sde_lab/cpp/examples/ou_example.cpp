#include <iostream>
#include <iomanip>
#include <cmath>
#include "sdelab/brownian.hpp"
#include "sdelab/solvers.hpp"
#include "sdelab/models.hpp"

int main() {
    double theta = 2.0, mu = 1.0, sigma = 0.5, x0 = 5.0, T = 4.0;
    int n_steps = 1000;
    int n_paths = 10000;
    unsigned int seed = 42;

    sdelab::OrnsteinUhlenbeck ou(theta, mu, sigma);

    // Check mean at several times
    double check_times[] = {0.5, 1.0, 2.0, 4.0};

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Ornstein-Uhlenbeck Process\n";
    std::cout << "  theta=" << theta << ", mu=" << mu
              << ", sigma=" << sigma << ", x0=" << x0 << "\n\n";

    for (double t_check : check_times) {
        int idx = static_cast<int>(t_check / (T / n_steps));
        double sum = 0.0;

        for (int p = 0; p < n_paths; ++p) {
            sdelab::BrownianMotion bm(0.0, T, n_steps, seed + p);
            auto dW = bm.sample_increments();

            auto f = [&](double t, double x) { return ou.drift(t, x); };
            auto g = [&](double t, double x) { return ou.diffusion(t, x); };

            auto X = sdelab::euler_maruyama(f, g, x0, bm.t(), dW);
            sum += X[idx];
        }

        double sample_mean = sum / n_paths;
        double exact_mean = ou.exact_mean(t_check, x0);
        std::cout << "  t=" << t_check
                  << "  E[X]=" << sample_mean
                  << " (exact " << exact_mean << ")\n";
    }

    return 0;
}
