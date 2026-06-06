from __future__ import annotations

"""
sdelab — A learning-oriented stochastic differential equation solver library.

Solves Itô SDEs of the form:

    dX_t = f(t, X_t) dt + g(t, X_t) dW_t

Supported solvers:
    - Euler-Maruyama
    - Milstein (scalar noise)

Supported models:
    - Brownian motion
    - Geometric Brownian Motion (GBM)
    - Ornstein-Uhlenbeck process
    - Vasicek model
"""

from sdelab.brownian import BrownianMotion
from sdelab.solvers import euler_maruyama, milstein
from sdelab.models import (
    BrownianMotionSDE,
    GeometricBrownianMotion,
    OrnsteinUhlenbeck,
    VasicekModel,
)
from sdelab.diagnostics import strong_convergence, weak_convergence

__all__ = [
    "BrownianMotion",
    "euler_maruyama",
    "milstein",
    "BrownianMotionSDE",
    "GeometricBrownianMotion",
    "OrnsteinUhlenbeck",
    "VasicekModel",
    "strong_convergence",
    "weak_convergence",
]
