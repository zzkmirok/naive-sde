#include <gtest/gtest.h>
#include <cmath>
#include "sdelab/models.hpp"

TEST(GBM, ExactMean) {
    sdelab::GeometricBrownianMotion gbm(0.1, 0.2);
    double expected = 100.0 * std::exp(0.1 * 1.0);
    EXPECT_NEAR(gbm.exact_mean(1.0, 100.0), expected, 1e-10);
}

TEST(GBM, ExactSolutionAtT0) {
    sdelab::GeometricBrownianMotion gbm(0.1, 0.2);
    double result = gbm.exact_solution(0.0, 100.0, 0.0);
    EXPECT_NEAR(result, 100.0, 1e-10);
}

TEST(GBM, DriftAndDiffusion) {
    sdelab::GeometricBrownianMotion gbm(0.05, 0.3);
    EXPECT_NEAR(gbm.drift(0.0, 100.0), 5.0, 1e-10);
    EXPECT_NEAR(gbm.diffusion(0.0, 100.0), 30.0, 1e-10);
    EXPECT_NEAR(gbm.diffusion_deriv(0.0, 100.0), 0.3, 1e-10);
}

TEST(OU, ExactMeanAtEquilibrium) {
    sdelab::OrnsteinUhlenbeck ou(1.0, 2.0, 0.5);
    EXPECT_NEAR(ou.exact_mean(10.0, 2.0), 2.0, 1e-6);
}

TEST(OU, ExactMeanDecay) {
    sdelab::OrnsteinUhlenbeck ou(1.0, 0.0, 0.5);
    double mean = ou.exact_mean(5.0, 1.0);
    EXPECT_NEAR(mean, 0.0, 0.01);
}

TEST(OU, StationaryVariance) {
    sdelab::OrnsteinUhlenbeck ou(2.0, 0.0, 1.0);
    // sigma^2 / (2*theta) = 1 / 4 = 0.25
    EXPECT_NEAR(ou.exact_var(100.0), 0.25, 1e-6);
}

TEST(OU, AdditiveDiffusion) {
    sdelab::OrnsteinUhlenbeck ou(1.0, 0.0, 0.5);
    EXPECT_DOUBLE_EQ(ou.diffusion(0.0, 42.0), 0.5);
    EXPECT_DOUBLE_EQ(ou.diffusion_deriv(0.0, 42.0), 0.0);
}

TEST(Vasicek, ExactMean) {
    sdelab::VasicekModel v(0.5, 0.05, 0.01);
    double x0 = 0.03;
    double T = 2.0;
    double expected = 0.05 + (0.03 - 0.05) * std::exp(-0.5 * 2.0);
    EXPECT_NEAR(v.exact_mean(T, x0), expected, 1e-10);
}

TEST(Vasicek, EquivalentToOU) {
    double a = 0.8, b = 0.04, sigma = 0.02;
    sdelab::VasicekModel v(a, b, sigma);
    sdelab::OrnsteinUhlenbeck ou(a, b, sigma);
    double x0 = 0.06, T = 3.0;

    EXPECT_NEAR(v.exact_mean(T, x0), ou.exact_mean(T, x0), 1e-12);
    EXPECT_NEAR(v.exact_var(T), ou.exact_var(T), 1e-12);
    EXPECT_NEAR(v.drift(0.0, 0.05), ou.drift(0.0, 0.05), 1e-12);
}
