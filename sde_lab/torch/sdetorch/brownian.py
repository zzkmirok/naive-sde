from __future__ import annotations

"""
Brownian motion (Wiener process) generation using PyTorch.

See sdelab.brownian for mathematical details.
"""

import torch
from torch import Tensor


class BrownianMotion:
    """Generate sample paths of standard Brownian motion using PyTorch.

    Parameters
    ----------
    t_start : float
        Start time.
    t_end : float
        End time.
    n_steps : int
        Number of time steps.
    n_paths : int
        Number of independent sample paths.
    generator : torch.Generator
        Explicit random number generator.  Must be supplied by the caller
        — no hidden global RNG state is used.
    device : str
        PyTorch device (``"cpu"`` or ``"cuda"``).
    dtype : torch.dtype
        Floating point precision.

    Attributes
    ----------
    t : Tensor of shape ``(n_steps + 1,)``
        Time grid.
    dt : float
        Time step size.
    """

    def __init__(
        self,
        t_start: float = 0.0,
        t_end: float = 1.0,
        n_steps: int = 100,
        n_paths: int = 1,
        *,
        generator: torch.Generator,
        device: str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> None:
        if t_end <= t_start:
            raise ValueError("t_end must be greater than t_start")
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1")
        if n_paths < 1:
            raise ValueError("n_paths must be at least 1")

        self.t_start = t_start
        self.t_end = t_end
        self.n_steps = n_steps
        self.n_paths = n_paths
        self.dt = (t_end - t_start) / n_steps
        self.t = torch.linspace(t_start, t_end, n_steps + 1, device=device, dtype=dtype)
        self.device = device
        self.dtype = dtype
        self._generator = generator

    def sample_increments(self) -> Tensor:
        """Generate Brownian increments dW.

        Returns
        -------
        dW : Tensor of shape ``(n_paths, n_steps)``
            Each ``dW[i, j] ~ N(0, dt)``.  Matches ``self.device`` and
            ``self.dtype``.
        """
        return torch.randn(
            self.n_paths, self.n_steps,
            generator=self._generator,
            device=self.device,
            dtype=self.dtype,
        ) * (self.dt ** 0.5)

    def sample_paths(self) -> Tensor:
        """Generate full Brownian motion paths W_t starting from W_0 = 0.

        Returns
        -------
        W : Tensor of shape ``(n_paths, n_steps + 1)``
            Matches ``self.device`` and ``self.dtype``.
        """
        dW = self.sample_increments()
        W = torch.zeros(self.n_paths, self.n_steps + 1, device=self.device, dtype=self.dtype)
        W[:, 1:] = torch.cumsum(dW, dim=1)
        return W
