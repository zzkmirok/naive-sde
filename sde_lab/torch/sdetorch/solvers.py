from __future__ import annotations

"""
SDE solvers using PyTorch tensors.

See sdelab.solvers for mathematical details on Euler-Maruyama and Milstein.

Autograd
--------
The solvers preserve the autograd graph.  Gradients can flow through
the drift and diffusion function parameters back to the solver output.
No in-place operations are used on the solution tensor.
"""

from typing import Callable

import torch
from torch import Tensor

DriftFn = Callable[[float, Tensor], Tensor]
DiffusionFn = Callable[[float, Tensor], Tensor]
DiffusionDerivFn = Callable[[float, Tensor], Tensor]


def euler_maruyama(
    f: DriftFn,
    g: DiffusionFn,
    x0: float,
    t: Tensor,
    dW: Tensor,
) -> Tensor:
    """Euler-Maruyama solver using PyTorch.

    Computes::

        X_{n+1} = X_n + f(t_n, X_n) * dt + g(t_n, X_n) * dW_n

    This is a deterministic function of its inputs — no internal
    randomness is used.  ``dW`` must be supplied by the caller.

    The autograd graph is preserved: gradients flow through ``f`` and
    ``g`` parameters to the output.

    Parameters
    ----------
    f : callable ``(t: float, x: Tensor) -> Tensor``
        Drift.  Input/output shape ``(n_paths,)``.
    g : callable ``(t: float, x: Tensor) -> Tensor``
        Diffusion.  Same shape contract.
    x0 : float
        Initial condition, broadcast to every path.
    t : Tensor of shape ``(n_steps + 1,)``
        Time grid.
    dW : Tensor of shape ``(n_paths, n_steps)``
        Pre-generated Brownian increments.  ``device`` and ``dtype``
        are inferred from this tensor.

    Returns
    -------
    X : Tensor of shape ``(n_paths, n_steps + 1)``
        Solution paths.  Same ``device`` and ``dtype`` as *dW*.
    """
    n_paths, n_steps = dW.shape
    x = torch.full((n_paths,), x0, device=dW.device, dtype=dW.dtype)
    steps = [x]

    for i in range(n_steps):
        dt = (t[i + 1] - t[i]).item()
        x = x + f(t[i].item(), x) * dt + g(t[i].item(), x) * dW[:, i]
        steps.append(x)

    return torch.stack(steps, dim=1)


def milstein(
    f: DriftFn,
    g: DiffusionFn,
    g_prime: DiffusionDerivFn,
    x0: float,
    t: Tensor,
    dW: Tensor,
) -> Tensor:
    """Milstein solver using PyTorch.

    Adds a correction to Euler-Maruyama::

        X_{n+1} = X_n + f*dt + g*dW + 0.5*g*g'*(dW^2 - dt)

    No internal randomness.  The autograd graph is preserved.

    Parameters
    ----------
    f : callable ``(t: float, x: Tensor) -> Tensor``
        Drift.  Input/output shape ``(n_paths,)``.
    g : callable
        Diffusion.  Same shape contract.
    g_prime : callable
        Derivative dg/dx.  Same shape contract.
    x0 : float
        Initial condition.
    t : Tensor of shape ``(n_steps + 1,)``
        Time grid.
    dW : Tensor of shape ``(n_paths, n_steps)``
        Pre-generated Brownian increments.

    Returns
    -------
    X : Tensor of shape ``(n_paths, n_steps + 1)``
        Solution paths.  Same ``device`` and ``dtype`` as *dW*.
    """
    n_paths, n_steps = dW.shape
    x = torch.full((n_paths,), x0, device=dW.device, dtype=dW.dtype)
    steps = [x]

    for i in range(n_steps):
        dt = (t[i + 1] - t[i]).item()
        g_val = g(t[i].item(), x)
        x = (
            x
            + f(t[i].item(), x) * dt
            + g_val * dW[:, i]
            + 0.5 * g_val * g_prime(t[i].item(), x) * (dW[:, i] ** 2 - dt)
        )
        steps.append(x)

    return torch.stack(steps, dim=1)
