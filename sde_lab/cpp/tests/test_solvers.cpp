#include <gtest/gtest.h>
#include <cmath>
#include "sdelab/brownian.hpp"
#include "sdelab/solvers.hpp"
#include "sdelab/models.hpp"

TEST(EulerMaruyama, DeterministicODE) {
    // dX = X dt => X(1) = exp(1)
    auto f = [](double, double x) { return x; };
    auto g = [](double, double) { return 0.0; };

    int n_steps = 10000;
    double T = 1.0;
    sdelab::BrownianMotion bm(0.0, T, n_steps, 42);
    std::vector<double> dW(n_steps, 0.0); // no noise

    auto X = sdelab::euler_maruyama(f, g, 1.0, bm.t(), dW);
    EXPECT_NEAR(X.back(), std::exp(1.0), 1e-3);
}

TEST(EulerMaruyama, InitialCondition) {
    auto f = [](double, double) { return 0.0; };
    auto g = [](double, double) { return 0.0; };
    double x0 = 3.14;

    sdelab::BrownianMotion bm(0.0, 1.0, 100, 42);
    std::vector<double> dW(100, 0.0);

    auto X = sdelab::euler_maruyama(f, g, x0, bm.t(), dW);
    EXPECT_DOUBLE_EQ(X[0], x0);
    for (const auto& v : X) EXPECT_DOUBLE_EQ(v, x0);
}

TEST(EulerMaruyama, OutputSize) {
    auto f = [](double, double) { return 0.0; };
    auto g = [](double, double) { return 1.0; };
    int n_steps = 50;
    sdelab::BrownianMotion bm(0.0, 1.0, n_steps, 42);
    auto dW = bm.sample_increments();
    auto X = sdelab::euler_maruyama(f, g, 0.0, bm.t(), dW);
    EXPECT_EQ(static_cast<int>(X.size()), n_steps + 1);
}

TEST(Milstein, AdditiveNoiseMatchesEM) {
    // For OU (additive noise), Milstein = EM
    sdelab::OrnsteinUhlenbeck ou(1.0, 0.0, 0.5);
    auto f = [&](double t, double x) { return ou.drift(t, x); };
    auto g = [&](double t, double x) { return ou.diffusion(t, x); };
    auto gp = [&](double t, double x) { return ou.diffusion_deriv(t, x); };

    sdelab::BrownianMotion bm(0.0, 1.0, 100, 42);
    auto dW = bm.sample_increments();

    auto X_em = sdelab::euler_maruyama(f, g, 1.0, bm.t(), dW);
    auto X_mil = sdelab::milstein(f, g, gp, 1.0, bm.t(), dW);

    for (size_t i = 0; i < X_em.size(); ++i) {
        EXPECT_NEAR(X_em[i], X_mil[i], 1e-12);
    }
}

TEST(Milstein, OutputSize) {
    auto f = [](double, double) { return 0.0; };
    auto g = [](double, double) { return 1.0; };
    auto gp = [](double, double) { return 0.0; };
    int n_steps = 50;
    sdelab::BrownianMotion bm(0.0, 1.0, n_steps, 42);
    auto dW = bm.sample_increments();
    auto X = sdelab::milstein(f, g, gp, 0.0, bm.t(), dW);
    EXPECT_EQ(static_cast<int>(X.size()), n_steps + 1);
}
