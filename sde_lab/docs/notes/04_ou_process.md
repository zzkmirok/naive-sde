# Ornstein-Uhlenbeck Process

## Definition

The Ornstein-Uhlenbeck (OU) process is the prototypical mean-reverting SDE:

$$dX_t = \theta (\mu - X_t) \, dt + \sigma \, dW_t$$

where:
- $\theta > 0$ is the speed of mean reversion
- $\mu$ is the long-term mean
- $\sigma > 0$ is the volatility
- $W_t$ is a standard Brownian motion

## Key Properties

**Mean reversion:** When $X_t > \mu$, the drift $\theta(\mu - X_t) < 0$ pulls the process down. When $X_t < \mu$, the drift pulls it up.

**Conditional moments:**

$$\mathbb{E}[X_t \mid X_0] = \mu + (X_0 - \mu) e^{-\theta t}$$

$$\text{Var}(X_t \mid X_0) = \frac{\sigma^2}{2\theta} \left(1 - e^{-2\theta t}\right)$$

**Stationary distribution:** As $t \to \infty$:

$$X_\infty \sim \mathcal{N}\left(\mu, \frac{\sigma^2}{2\theta}\right)$$

## Exact Solution

$$X_t = \mu + (X_0 - \mu) e^{-\theta t} + \sigma \int_0^t e^{-\theta(t-s)} \, dW_s$$

The stochastic integral is Gaussian with mean 0 and variance $\frac{\sigma^2}{2\theta}(1 - e^{-2\theta t})$.

## Vasicek Model

The Vasicek interest rate model is mathematically identical to OU:

$$dr_t = a(b - r_t) \, dt + \sigma \, dW_t$$

with the correspondence $\theta \leftrightarrow a$, $\mu \leftrightarrow b$.

## Numerical Notes

The OU process has **additive noise** ($g = \sigma$ is constant), so:
- Milstein reduces to Euler-Maruyama ($g' = 0$)
- The Euler-Maruyama method works well
- For exact simulation, one can sample the conditional Gaussian directly

## Applications

- Interest rate modeling (Vasicek)
- Mean-reverting commodity prices
- Physics: velocity of a Brownian particle with friction
- Neuroscience: membrane potential dynamics
