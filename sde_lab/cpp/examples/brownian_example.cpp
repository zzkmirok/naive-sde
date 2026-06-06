#include <iostream>
#include <iomanip>
#include "sdelab/brownian.hpp"

int main() {
    double T = 1.0;
    int n_steps = 500;
    unsigned int seed = 42;

    sdelab::BrownianMotion bm(0.0, T, n_steps, seed);
    auto W = bm.sample_path();

    std::cout << "Brownian Motion: T=" << T << ", n_steps=" << n_steps
              << ", dt=" << std::fixed << std::setprecision(4) << bm.dt() << "\n";
    std::cout << "W(0) = " << W[0] << "\n";
    std::cout << "W(T) = " << W.back() << "\n";

    // Print a few values
    std::cout << "\nSample values:\n";
    int step = n_steps / 10;
    for (int i = 0; i <= n_steps; i += step) {
        std::cout << "  t=" << std::setw(6) << bm.t()[i]
                  << "  W=" << std::setw(10) << W[i] << "\n";
    }

    return 0;
}
