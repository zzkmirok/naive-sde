#include <gtest/gtest.h>
#include <cmath>
#include <numeric>
#include "sdelab/brownian.hpp"

TEST(BrownianMotion, InitialValueIsZero) {
    sdelab::BrownianMotion bm(0.0, 1.0, 100, 42);
    auto W = bm.sample_path();
    EXPECT_DOUBLE_EQ(W[0], 0.0);
}

TEST(BrownianMotion, CorrectSize) {
    int n_steps = 200;
    sdelab::BrownianMotion bm(0.0, 1.0, n_steps, 42);
    auto W = bm.sample_path();
    EXPECT_EQ(static_cast<int>(W.size()), n_steps + 1);
}

TEST(BrownianMotion, IncrementsSize) {
    int n_steps = 100;
    sdelab::BrownianMotion bm(0.0, 1.0, n_steps, 42);
    auto dW = bm.sample_increments();
    EXPECT_EQ(static_cast<int>(dW.size()), n_steps);
}

TEST(BrownianMotion, IncrementsMeanApproximatelyZero) {
    int n_steps = 100000;
    sdelab::BrownianMotion bm(0.0, 1.0, n_steps, 42);
    auto dW = bm.sample_increments();
    double mean = std::accumulate(dW.begin(), dW.end(), 0.0) / n_steps;
    EXPECT_NEAR(mean, 0.0, 0.01);
}

TEST(BrownianMotion, IncrementsVarianceIsDt) {
    int n_steps = 100000;
    sdelab::BrownianMotion bm(0.0, 1.0, n_steps, 42);
    auto dW = bm.sample_increments();
    double mean = std::accumulate(dW.begin(), dW.end(), 0.0) / n_steps;
    double var = 0.0;
    for (auto v : dW) var += (v - mean) * (v - mean);
    var /= n_steps;
    EXPECT_NEAR(var, bm.dt(), bm.dt() * 0.05);
}

TEST(BrownianMotion, Reproducibility) {
    sdelab::BrownianMotion bm1(0.0, 1.0, 100, 42);
    sdelab::BrownianMotion bm2(0.0, 1.0, 100, 42);
    auto W1 = bm1.sample_path();
    auto W2 = bm2.sample_path();
    for (size_t i = 0; i < W1.size(); ++i) {
        EXPECT_DOUBLE_EQ(W1[i], W2[i]);
    }
}

TEST(BrownianMotion, TimeGrid) {
    sdelab::BrownianMotion bm(0.0, 1.0, 10, 42);
    auto& t = bm.t();
    EXPECT_EQ(static_cast<int>(t.size()), 11);
    EXPECT_NEAR(t[0], 0.0, 1e-15);
    EXPECT_NEAR(t[10], 1.0, 1e-15);
    EXPECT_NEAR(bm.dt(), 0.1, 1e-15);
}

TEST(BrownianMotion, InvalidParameters) {
    EXPECT_THROW(sdelab::BrownianMotion(1.0, 0.0, 100, 42), std::invalid_argument);
    EXPECT_THROW(sdelab::BrownianMotion(0.0, 1.0, 0, 42), std::invalid_argument);
}
