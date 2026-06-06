# Euler-Maruyama Method

## The Problem

We solve the Itô stochastic differential equation:

$$dX_t = f(t, X_t) \, dt + g(t, X_t) \, dW_t$$

where $f$ is the **drift**, $g$ is the **diffusion**, and $W_t$ is a standard Brownian motion.

## The Method

The Euler-Maruyama method is the stochastic analogue of the Euler method for ODEs.

On a time grid $0 = t_0 < t_1 < \cdots < t_N = T$ with step $\Delta t$:

$$X_{n+1} = X_n + f(t_n, X_n) \, \Delta t + g(t_n, X_n) \, \Delta W_n$$

where $\Delta W_n = W_{t_{n+1}} - W_{t_n} \sim \mathcal{N}(0, \Delta t)$.

## Convergence

- **Strong order of convergence:** $p = 0.5$

$$\mathbb{E}[|X_N - X(T)|] = O(\Delta t^{0.5})$$

- **Weak order of convergence:** $q = 1.0$

$$|\mathbb{E}[\varphi(X_N)] - \mathbb{E}[\varphi(X(T))]| = O(\Delta t)$$

## Milstein Improvement

The Milstein method adds a correction term using $g' = \partial g / \partial x$:

$$X_{n+1} = X_n + f(t_n, X_n) \, \Delta t + g(t_n, X_n) \, \Delta W_n + \frac{1}{2} g(t_n, X_n) \, g'(t_n, X_n) \left( (\Delta W_n)^2 - \Delta t \right)$$

This achieves **strong order 1.0** for scalar noise.

**Note:** When $g$ does not depend on $x$ (additive noise), $g' = 0$ and Milstein reduces to Euler-Maruyama.

## When to Use What

| Scenario | Recommended Solver |
|---|---|
| Additive noise ($g$ constant) | Euler-Maruyama (Milstein adds nothing) |
| Multiplicative noise, need pathwise accuracy | Milstein |
| Quick prototype, weak accuracy sufficient | Euler-Maruyama |

## Implementation Notes

- Both solvers accept pre-generated Brownian increments `dW`.
- This allows pathwise comparison between solvers using the same noise.
- The same `dW` can be subsampled for convergence analysis.
