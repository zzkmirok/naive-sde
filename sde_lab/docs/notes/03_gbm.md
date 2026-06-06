# Geometric Brownian Motion (GBM)

## Definition

Geometric Brownian Motion is the standard model for stock prices in the Black-Scholes framework:

$$dS_t = \mu \, S_t \, dt + \sigma \, S_t \, dW_t$$

where:
- $\mu$ is the drift (expected return)
- $\sigma > 0$ is the volatility
- $S_0 > 0$ is the initial price

## Exact Solution

Applying Itô's lemma to $\ln S_t$:

$$d(\ln S_t) = \left(\mu - \frac{\sigma^2}{2}\right) dt + \sigma \, dW_t$$

Integrating:

$$S_t = S_0 \exp\left[\left(\mu - \frac{\sigma^2}{2}\right) t + \sigma W_t\right]$$

## Moments

$$\mathbb{E}[S_t] = S_0 \, e^{\mu t}$$

$$\text{Var}(S_t) = S_0^2 \, e^{2\mu t} \left(e^{\sigma^2 t} - 1\right)$$

Note: $S_t$ is **log-normally** distributed. The median is $S_0 \exp((\mu - \sigma^2/2) t) < \mathbb{E}[S_t]$.

## Numerical Methods

For GBM, the diffusion is $g(t, S) = \sigma S$ with $g'(S) = \sigma$, so:

- **Euler-Maruyama** has strong order 0.5
- **Milstein** has strong order 1.0 (the correction term is non-trivial)

The Milstein correction for GBM:

$$\frac{1}{2} \sigma^2 S_n \left((\Delta W_n)^2 - \Delta t\right)$$

## Why GBM Matters

- Foundation of the Black-Scholes option pricing model
- Simplest model with multiplicative noise
- Has an exact solution, making it ideal for testing solver accuracy
- Demonstrates the difference between Euler-Maruyama and Milstein
