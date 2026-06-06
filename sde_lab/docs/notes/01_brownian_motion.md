# Brownian Motion (Wiener Process)

## Definition

A standard Brownian motion $W_t$ is a continuous-time stochastic process satisfying:

1. $W_0 = 0$
2. **Independent increments:** For $0 \le s < t \le u < v$, $W_t - W_s$ and $W_v - W_u$ are independent.
3. **Gaussian increments:** $W_t - W_s \sim \mathcal{N}(0, t - s)$
4. **Continuous paths:** $t \mapsto W_t$ is continuous almost surely.

## Key Properties

- $\mathbb{E}[W_t] = 0$
- $\text{Var}(W_t) = t$
- $\text{Cov}(W_s, W_t) = \min(s, t)$
- $W_t$ is nowhere differentiable (a.s.)
- Quadratic variation: $\langle W \rangle_t = t$

## Discrete Approximation

On a time grid $0 = t_0 < t_1 < \cdots < t_N = T$ with step $\Delta t = T/N$:

$$\Delta W_i = W_{t_{i+1}} - W_{t_i} = \sqrt{\Delta t} \cdot Z_i, \quad Z_i \sim \mathcal{N}(0, 1)$$

The path is reconstructed via cumulative sum:

$$W_{t_k} = \sum_{i=0}^{k-1} \Delta W_i$$

## Brownian Motion with Drift

A Brownian motion with drift $\mu$ and volatility $\sigma$:

$$X_t = x_0 + \mu t + \sigma W_t$$

This satisfies:

$$dX_t = \mu \, dt + \sigma \, dW_t$$

with $\mathbb{E}[X_t] = x_0 + \mu t$ and $\text{Var}(X_t) = \sigma^2 t$.

## Implementation Notes

- We use `numpy.random.default_rng` for reproducible generation.
- Paths are stored as 2D arrays: `(n_paths, n_steps + 1)`.
- The same seed always produces the same paths.
