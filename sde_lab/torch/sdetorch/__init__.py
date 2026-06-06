from __future__ import annotations

"""
sdetorch — PyTorch-based stochastic differential equation solvers.

GPU-compatible SDE solvers using the same API concepts as sdelab (NumPy).

Solves Itô SDEs:
    dX_t = f(t, X_t) dt + g(t, X_t) dW_t
"""

from sdetorch.brownian import BrownianMotion
from sdetorch.solvers import euler_maruyama, milstein
from sdetorch.models import (
    BrownianMotionSDE,
    GeometricBrownianMotion,
    OrnsteinUhlenbeck,
    VasicekModel,
)

__all__ = [
    "BrownianMotion",
    "euler_maruyama",
    "milstein",
    "BrownianMotionSDE",
    "GeometricBrownianMotion",
    "OrnsteinUhlenbeck",
    "VasicekModel",
]
