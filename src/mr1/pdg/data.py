"""Inputs of the PDG engine: the flat per-voxel properties."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

SINC_EDGE_OFFSET = 0.5
"""Half-step offset of the smoothed `'sinc'` voxel cutoff [cycles/m]."""
SINC_EDGE_STEEPNESS = 100.0
"""Steepness of the smoothed `'sinc'` voxel cutoff [m/cycles]."""


VoxelShape = Literal['sinc', 'box', 'point']


@dataclass(frozen=True, eq=False)
class Voxels:
    """Everything the main pass needs per voxel, flattened to `(voxels,)`.

    Built by `mr1.SimPhantom.voxels`. Positions and k-space use
    (z, y, x) order and SI units.
    """

    m0: torch.Tensor
    """Equilibrium magnetization (real or complex)."""
    r1: torch.Tensor
    """Longitudinal relaxation rate [1/s]."""
    r2: torch.Tensor
    """Transverse relaxation rate [1/s]."""
    r2dash: torch.Tensor
    """Reversible dephasing rate [1/s]."""
    d: torch.Tensor
    """Apparent diffusion coefficient [m²/s]."""
    b0: torch.Tensor
    """Off-resonance [Hz]."""
    b1: torch.Tensor
    """Relative (complex) transmit field."""
    pos: torch.Tensor
    """Position [m], `(voxels, 3)`."""
    coil: torch.Tensor
    """Receive sensitivity, complex `(coils, voxels)`."""
    nyquist: torch.Tensor
    """Highest spatial frequency of the voxel grid [cycles/m], `(3,)`."""
    voxel_shape: VoxelShape = 'sinc'
    """Intra-voxel dephasing model."""
    component: torch.Tensor | None = None
    """Tissue component index `(voxels,)` when maps have multiple leading tissue components, else None."""

    @property
    def device(self) -> torch.device:
        """Device of the voxel tensors."""
        return self.pos.device

    def __len__(self) -> int:
        """Return the number of voxels."""
        return self.pos.shape[0]

    def dephasing(self, k: torch.Tensor) -> torch.Tensor:
        """Attenuation of a voxel's signal at k-space positions ``k`` `(..., 3)` [cycles/m].

        ``'sinc'`` voxels are band-limited: a box in k-space up to the Nyquist
        frequency, smoothed by a steep sigmoid to stay differentiable. ``'box'``
        voxels attenuate by a sinc; ``'point'`` voxels do not dephase.
        """
        if self.voxel_shape == 'sinc':
            return torch.sigmoid((self.nyquist - k.abs() + SINC_EDGE_OFFSET) * SINC_EDGE_STEEPNESS).prod(-1)
        if self.voxel_shape == 'box':
            return torch.sinc(k * (0.5 / self.nyquist)).prod(-1)
        if self.voxel_shape == 'point':
            return torch.ones_like(k[..., 0])
        raise ValueError(f'Unknown voxel shape {self.voxel_shape!r}')

    @property
    def dtype(self) -> torch.dtype:
        """Real dtype of the simulation, float32 or float64; complex values use `complex_dtype`."""
        return self.pos.dtype

    @property
    def complex_dtype(self) -> torch.dtype:
        """Complex dtype of the simulation, complex64 or complex128."""
        return self.pos.dtype.to_complex()
