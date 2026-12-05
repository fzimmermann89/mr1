"""Through-plane flow: spins that move along z and carry the history of the pulses they pass through.

The flowing spins are spin packets that move with the fluid (a Lagrangian description): every packet keeps its
magnetization, relaxes, and is rotated by every pulse where it is when the pulse plays, so the slice profile of
the sequence and the inflow of fresh spins follow from the motion alone, without a separate inflow model.

Conventions:

- **Direction and velocity.** The spins move along z (the slice direction) with a velocity [m/s] that is constant
  in time, a scalar or a map `(y, x)` (one per column, e.g. a laminar profile). Positive velocities flow towards
  +z. Time counts from the center of the first pulse.
- **Spatial sampling.** The maps `(z, y, x)` cover the field of view, the *window* of thickness ``fov.z``. Every
  voxel is ``samples`` packets, spread evenly over its thickness ``fov.z / z`` at the start, each with an equal
  share of its magnetization, as `mr1.model.make_voxels` with ``slice_samples``. A packet should be thinner than
  the slice and than the distance it moves in a repetition; the window should extend beyond the slice.
- **Entry.** The fluid beyond the window has the properties of the voxels at its edges. Every voxel whose packets
  are in the window at any time of the sequence is simulated from the start: the column extends upstream by the
  distance the fluid moves during the sequence, in whole voxels. A packet starts with the initial magnetization of
  the maps (relaxed by default), so spins enter the window fresh, unless a pulse rotated them upstream (e.g. a
  non-selective pulse, or the side lobes of a slice profile): that is part of their history.
- **Replacement.** Packets are never reset or recycled: a packet that leaves the window keeps its magnetization and
  is still received (with the sensitivity at its position, see below). Its place is taken by the packet behind it.
  The cost grows with the distance the fluid moves: the packets of ``window + |velocity| · duration``.
- **Transmit and receive.** The transmit field (``relative_b1``) and the off-resonance of a packet are those of the
  voxel it starts in. The receive sensitivity is evaluated where a packet is at every ADC sample: the coil
  sensitivities, interpolated linearly between voxel centers and constant beyond the edge voxels; coil
  sensitivities without a z dimension (``z = 1``) or one homogeneous coil are the same everywhere along the flow.
  The sensitivities of all coils, ADC samples and packets are held in memory at once.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping

import torch
from mr2.data import CsmData, SpatialDimension

from mr1.model.phantom import MAP_NAMES, make_voxels, maps_shape
from mr1.pdg.data import Voxels, VoxelShape
from mr1.pdg.execute import ReceiveField, VoxelMotion


@dataclasses.dataclass(frozen=True, eq=False)
class ThroughPlaneFlow:
    """Flow along z through the slices of a sequence, see `mr1.model.flow` for the conventions."""

    velocity: torch.Tensor | float
    """Velocity along z [m/s], a scalar or a map `(y, x)`; positive towards +z. May require gradients."""


@dataclasses.dataclass(frozen=True, eq=False)
class FlowVoxels:
    """The spin packets of a flow, ready for `mr1.pdg.execute`."""

    voxels: Voxels
    """The packets, at their positions at the center of the first pulse."""
    motion: VoxelMotion
    """Positions of the packets over time."""
    receive: ReceiveField | None
    """Receive sensitivity of the coils, or None for one homogeneous coil (``voxels.coil``)."""
    window: tuple[float, float]
    """The window, from the lower to the upper edge of the field of view along z [m]."""


def grid_receive(csm: CsmData | torch.Tensor, fov: SpatialDimension[float]) -> ReceiveField:
    """Get the receive field of coil sensitivity maps on a voxel grid.

    Parameters
    ----------
    csm
        Coil sensitivities `(coils, z, y, x)`, or `CsmData` with singleton other dimensions.
    fov
        Field of view of the grid [m]; voxel centers as in `mr1.model.make_voxels`.

    Returns
    -------
        The sensitivity at positions (z, y, x) [m], interpolated linearly between voxel centers and constant beyond
        the edge voxels, differentiable with respect to the positions and the maps.
    """
    data = csm.data if isinstance(csm, CsmData) else csm
    if data.ndim < 4:
        raise ValueError(f'Coil sensitivities need at least 4 dimensions (coils, z, y, x), got {data.shape}')
    data = data.reshape(-1, *data.shape[-4:])
    if data.shape[0] != 1:
        raise ValueError('Coil sensitivities with other dimensions are not supported')
    data = data[0]
    grid = data.shape[-3:]
    voxel = [f / n for f, n in zip(fov.zyx, grid, strict=True)]
    first = [(-(n // 2)) * d for n, d in zip(grid, voxel, strict=True)]
    span = [(n - 1) * d for n, d in zip(grid, voxel, strict=True)]

    def receive(positions: torch.Tensor) -> torch.Tensor:
        dtype = positions.dtype
        maps = data.to(device=positions.device, dtype=dtype.to_complex())
        channels = torch.cat((maps.real, maps.imag))[None]  # (1, 2 coils, z, y, x)
        flat = positions.reshape(-1, 3)
        # grid_sample takes (x, y, z) in [-1, 1] from the first to the last voxel center.
        normalized = [
            2 * (flat[:, axis] - first[axis]) / span[axis] - 1 if span[axis] > 0 else torch.zeros_like(flat[:, axis])
            for axis in (2, 1, 0)
        ]
        sampled = torch.nn.functional.grid_sample(
            channels,
            torch.stack(normalized, -1)[None, :, None, None],
            mode='bilinear',
            padding_mode='border',
            align_corners=True,
        )[0, :, :, 0, 0]
        coils = len(maps)
        return torch.complex(sampled[:coils], sampled[coils:]).reshape(coils, *positions.shape[:-1])

    return receive


def flow_voxels(
    maps: Mapping[str, torch.Tensor | None],
    fov: SpatialDimension[float],
    flow: ThroughPlaneFlow,
    duration: float,
    csm: CsmData | torch.Tensor | None = None,
    voxel_shape: VoxelShape = 'sinc',
    m0_threshold: float | None = 1e-6,
    samples: int = 1,
) -> FlowVoxels:
    """Get the spin packets of maps in which spins flow along z, see `mr1.model.flow` for the conventions.

    Parameters
    ----------
    maps
        Parameter maps by name as for `mr1.model.make_voxels`, broadcastable to `(*tissues, z, y, x)`; without
        exchange.
    fov
        Field of view [m]: the window is ``fov.z`` thick.
    flow
        The flow.
    duration
        Duration of the sequence from the center of the first pulse [s]: the column extends upstream by the
        distance the fluid moves in this time.
    csm
        Coil sensitivities `(coils, z, y, x)` or `CsmData`, received where the packets are. None: one homogeneous
        coil.
    voxel_shape
        Intra-voxel dephasing model of the packets, see `mr1.pdg.data.Voxels.dephasing`.
    m0_threshold
        Drop voxels with ``|m0|`` (and ``|initial|``) at or below this value, see `mr1.model.make_voxels`.
    samples
        Packets per voxel along z.

    Returns
    -------
        The packets, their motion and the receive field.
    """
    if maps.get('exchange') is not None:
        raise ValueError('Flow does not support exchange between pools')
    shape = maps_shape(maps)
    tissues, (nz, ny, nx) = math.prod(shape[:-3]), shape[-3:]
    device = maps['m0'].device  # ty: ignore[missing-union-attribute]
    velocity = torch.as_tensor(flow.velocity, device=device)
    if velocity.ndim not in (0, 2):
        raise ValueError(f'The velocity must be a scalar or a map (y, x), got shape {tuple(velocity.shape)}')
    velocity = velocity.expand(ny, nx)
    thickness = fov.z / nz
    window = ((-(nz // 2) - 0.5) * thickness, (nz - nz // 2 - 0.5) * thickness)

    # The column extends beyond both edges by whole voxels with the properties of the edge voxels. Keep the voxels
    # whose packets cross the window during the sequence: an interval of rows per column, before materializing any.
    travel = velocity.detach().double().flatten() * duration
    extent = thickness / 2 * (samples - 1) / samples  # from the center of a voxel to its outer packets
    first = torch.ceil((window[0] - extent - travel.clamp(min=0)) / thickness).long() + nz // 2
    last = torch.floor((window[1] + extent - travel.clamp(max=0)) / thickness).long() + nz // 2
    rows_per_column = (last - first + 1).clamp(min=0)
    column = torch.repeat_interleave(torch.arange(ny * nx, device=device), rows_per_column)
    start = torch.cumsum(rows_per_column, 0) - rows_per_column
    row = first[column] + torch.arange(len(column), device=device) - start[column]  # rows of the maps, any integer
    y, x = column // nx, column % nx
    gathered = {
        name: value.to(device).expand(shape).reshape(tissues, nz, ny, nx)[:, row.clamp(0, nz - 1), y, x]
        for name in MAP_NAMES
        if name != 'exchange' and (value := maps.get(name)) is not None
    }  # (tissues, voxels)
    magnetization = gathered['m0'].detach().abs()
    if 'initial' in gathered:
        magnetization = torch.maximum(magnetization, gathered['initial'].detach().abs())
    threshold = -1.0 if m0_threshold is None else m0_threshold
    tissue, index = (magnetization > threshold).nonzero().unbind(1)
    flat = {name: value[tissue, index] for name, value in gathered.items()}
    row, y, x = row[index], y[index], x[index]

    # The parameters of the voxels as a column along z; their positions and voxel size are those of the maps.
    voxels = make_voxels(
        {name: value[:, None, None] for name, value in flat.items()},
        SpatialDimension(thickness * len(index), fov.y, fov.x),
        None,
        voxel_shape,
        None,
        samples,
    )
    dtype = voxels.dtype
    within = (torch.arange(samples, device=device, dtype=torch.float64) - (samples - 1) / 2) / samples * thickness
    center = torch.stack(
        ((row - nz // 2) * thickness, (y - ny // 2) * (fov.y / ny), (x - nx // 2) * (fov.x / nx)), -1
    ).double()
    pos = center.repeat_interleave(samples, 0)
    pos[:, 0] += within.repeat(len(index))
    pos = pos.to(dtype)
    nyquist = torch.tensor((samples * nz, ny, nx), dtype=dtype, device=device) / (
        2 * torch.tensor(fov.zyx, dtype=dtype, device=device)
    )
    coil, receive = voxels.coil, None
    if csm is not None:
        data = csm.data if isinstance(csm, CsmData) else csm
        if data.ndim < 4 or math.prod(data.shape[:-4]) != 1:
            raise ValueError(f'Coil sensitivities need the dimensions (coils, z, y, x), got {tuple(data.shape)}')
        data = data.reshape(data.shape[-4:]).to(device)
        if data.shape[-3] == 1:  # the same sensitivity along the flow: static
            planar = data[:, 0].broadcast_to((len(data), ny, nx))[:, y, x]
            coil = planar.to(voxels.complex_dtype).repeat_interleave(samples, 1)
        else:
            receive = grid_receive(data, fov)
    component = None if tissues == 1 else tissue.repeat_interleave(samples)
    voxels = dataclasses.replace(voxels, pos=pos, nyquist=nyquist, coil=coil, component=component)
    speed = velocity.to(dtype)[y, x].repeat_interleave(samples)
    axis = torch.tensor((1.0, 0.0, 0.0), dtype=dtype, device=device)
    reference = voxels.pos

    def motion(time: torch.Tensor) -> torch.Tensor:
        return reference + time.to(dtype)[:, None, None] * (speed[:, None] * axis)

    return FlowVoxels(voxels, motion, receive, window)
