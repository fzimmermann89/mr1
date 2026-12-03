"""Tissue maps for simulation."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import torch
from mr2.data import CsmData, Dataclass, SpatialDimension
from mr2.phantoms.brainweb import VALUES_3T_RANDOMIZED, BrainwebTissue
from typing_extensions import Self

from mr1.pdg.data import Voxels, VoxelShape

MAP_NAMES = ('m0', 't1', 't2', 't2dash', 'adc', 'b0', 'relative_b1')
"""Parameter maps of the simulation, in the order of `mr1.PDGSignalModel.forward`."""

MAP_DEFAULTS = {'t2dash': float('inf'), 'adc': 0.0, 'b0': 0.0, 'relative_b1': 1.0}
"""Values of the optional parameter maps when they are not given."""


def grid_shape(*maps: torch.Tensor | None) -> torch.Size:
    """Broadcast shape of parameter maps, padded to at least `(z, y, x)`."""
    shape = torch.broadcast_shapes(*(m.shape for m in maps if m is not None))
    return torch.Size((1,) * (3 - len(shape))) + shape


def simulation_dtype(*maps: torch.Tensor | None) -> torch.dtype:
    """Real dtype of a simulation of these maps: the highest floating-point precision, at least float32.

    float32 (or narrower) maps simulate in float32 and complex64; float64 maps in float64 and complex128.
    Without floating-point maps, `torch.get_default_dtype` (at least float32).
    """
    dtype: torch.dtype | None = None
    for value in maps:
        if value is not None and (value.is_floating_point() or value.is_complex()):
            real = value.real.dtype if value.is_complex() else value.dtype
            dtype = real if dtype is None else torch.promote_types(dtype, real)
    dtype = torch.get_default_dtype() if dtype is None else dtype
    return torch.promote_types(dtype, torch.float32)


def make_voxels(
    maps: Mapping[str, torch.Tensor | None],
    fov: SpatialDimension[float],
    csm: CsmData | torch.Tensor | None = None,
    voxel_shape: VoxelShape = 'sinc',
    m0_threshold: float | None = 1e-6,
) -> Voxels:
    """Flatten parameter maps on a voxel grid into the voxels to simulate.

    Parameters
    ----------
    maps
        ``m0``, ``t1``, ``t2`` and optionally ``t2dash``, ``adc``, ``b0`` and
        ``relative_b1`` (see `SimPhantom`), broadcastable to
        `(*tissues, z, y, x)`. Tissue components (leading dimensions) of a
        voxel add up. Their precision sets that of the simulation, see `simulation_dtype`.
    fov
        Field of view [m]; the voxel size is ``fov / (z, y, x)``.
    csm
        Coil sensitivities `(coils, z, y, x)`, or `CsmData` with singleton
        other dimensions. Defaults to one homogeneous coil.
    voxel_shape
        Intra-voxel dephasing model, see `mr1.pdg.data.Voxels.dephasing`.
    m0_threshold
        Drop tissue voxels with ``|m0|`` at or below this value. ``None`` keeps all voxels
        (needed when optimizing ``m0`` from zero, since masked voxels receive zero gradient).

    Returns
    -------
        The voxels.
    """
    shape = grid_shape(*maps.values())
    device = maps['m0'].device  # ty: ignore[missing-union-attribute]
    dtype = simulation_dtype(*maps.values())
    flat = {}
    for name in MAP_NAMES:
        value = maps.get(name)
        target = dtype.to_complex() if (value is not None and value.is_complex()) or name == 'relative_b1' else dtype
        if value is None:
            value = torch.full((), MAP_DEFAULTS[name], device=device, dtype=target)
        else:
            value = value.to(device=device, dtype=target)
        flat[name] = value.expand(shape).reshape(-1)
    spatial, tissues = shape[-3:], math.prod(shape[:-3])
    axes = [
        (torch.arange(n, device=device, dtype=dtype) - n // 2) * (f / n) for n, f in zip(spatial, fov.zyx, strict=True)
    ]
    pos = torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1).reshape(1, -1, 3).expand(tissues, -1, -1)
    pos = pos.reshape(-1, 3)
    component = torch.arange(tissues, device=device).repeat_interleave(math.prod(spatial)) if tissues > 1 else None
    if csm is None:
        coil = torch.ones((1, math.prod(spatial)), dtype=dtype.to_complex(), device=device)
    else:
        coil_data = csm.data if isinstance(csm, CsmData) else csm
        if coil_data.ndim < 4:
            raise ValueError(f'Coil sensitivities need at least 4 dimensions (coils, z, y, x), got {coil_data.shape}')
        coil_data = coil_data.reshape(-1, *coil_data.shape[-4:])
        if coil_data.shape[0] != 1:
            raise ValueError('Coil sensitivities with other dimensions are not supported')
        coil = coil_data[0].broadcast_to((coil_data.shape[1], *spatial)).reshape(coil_data.shape[1], -1)
    coil = coil.to(device=device, dtype=dtype.to_complex()).repeat(1, tissues)
    if m0_threshold is not None:
        keep = (flat['m0'].abs() > m0_threshold).nonzero().flatten()
        flat = {name: value.index_select(0, keep) for name, value in flat.items()}
        pos = pos.index_select(0, keep)
        coil = coil.index_select(1, keep)
        if component is not None:
            component = component.index_select(0, keep)
    matrix = torch.tensor(tuple(spatial), dtype=dtype, device=device)
    fov_zyx = torch.tensor(fov.zyx, dtype=dtype, device=device)
    times = torch.stack(torch.broadcast_tensors(flat['t1'], flat['t2'], flat['t2dash']))
    if bool(((times.detach() <= 0) & (flat['m0'].detach() != 0)).any()):
        raise ValueError("T1, T2 and T2' must be positive in voxels with m0")
    # Voxels without m0 may hold zeros (e.g. air): they get zero rates instead of infinities.
    r1, r2, r2dash = torch.where(times > 0, 1 / torch.where(times > 0, times, 1), 0)
    return Voxels(
        m0=flat['m0'],
        r1=r1,
        r2=r2,
        r2dash=r2dash,
        d=flat['adc'],
        b0=flat['b0'],
        b1=flat['relative_b1'].conj(),  # the engine's sense of rotation, see `mr1.pdg.lowering`
        pos=pos,
        coil=coil,
        nyquist=matrix / (2 * fov_zyx),
        voxel_shape=voxel_shape,
        component=component,
    )


class SimPhantom(Dataclass):
    """Tissue maps on a voxel grid: a convenience container for `mr1.PDGSignalModel`.

    All maps broadcast to `(*tissues, z, y, x)`. Leading dimensions hold
    multiple tissue components per voxel (partial volume): their signals add
    up, and each component gets its own prepass. SI units throughout.
    """

    m0: torch.Tensor
    """Equilibrium magnetization (proton density), real or complex."""
    t1: torch.Tensor
    """Longitudinal relaxation time [s]."""
    t2: torch.Tensor
    """Transverse relaxation time [s]."""
    fov: SpatialDimension[float]
    """Field of view [m]. The voxel size is ``fov / shape[-3:]``."""
    t2dash: torch.Tensor | None = None
    """Reversible dephasing time T2' [s]. None: no reversible dephasing."""
    adc: torch.Tensor | None = None
    """Apparent diffusion coefficient [m²/s]. None: no diffusion."""
    b0: torch.Tensor | None = None
    """Off-resonance [Hz]. None: on resonance."""
    relative_b1: torch.Tensor | None = None
    """Relative transmit field, real or complex (its phase adds to the pulse phase). None: 1."""
    voxel_shape: VoxelShape = 'sinc'
    """Intra-voxel dephasing model, see `mr1.pdg.data.Voxels.dephasing`."""

    @classmethod
    def from_brainweb(
        cls,
        fractions: Mapping[str, torch.Tensor],
        fov: SpatialDimension[float],
        parameters: Mapping[str, BrainwebTissue] = VALUES_3T_RANDOMIZED,  # ty: ignore[invalid-parameter-default]
        t2dash: Mapping[str, float] | float = float('inf'),
        adc: Mapping[str, float] | float = 0.0,
        rng: torch.Generator | None = None,
        **kwargs: torch.Tensor | str,
    ) -> Self:
        """Create a phantom with one tissue component per Brainweb class.

        Unlike the averaged maps of `mr2.phantoms.brainweb`, partial-volume
        voxels then decay as a sum of their tissues.

        Parameters
        ----------
        fractions
            Tissue fraction maps by class name, e.g. a sample of
            ``BrainwebSlices(what=('gry', 'wht', 'csf', ...))``. 2D maps get a singleton z dimension.
        fov
            Field of view [m].
        parameters
            Tissue parameters by class name, sampled once per class.
        t2dash
            T2' [s], per class or for all.
        adc
            Apparent diffusion coefficient [m²/s], per class or for all.
        rng
            Random generator for the parameter sampling.
        kwargs
            Further fields, e.g. ``b0`` or ``relative_b1`` maps `(z, y, x)`.
        """
        names = list(fractions)
        maps = torch.stack([fractions[n] if fractions[n].ndim >= 3 else fractions[n][None] for n in names])

        def per_class(value: Mapping[str, float] | float) -> torch.Tensor:
            values = [value[n] if isinstance(value, Mapping) else value for n in names]
            return torch.tensor(values, device=maps.device)[:, None, None, None]

        def sampled(sample: Callable[[BrainwebTissue, torch.Generator | None], torch.Tensor]) -> torch.Tensor:
            values = torch.stack([sample(parameters[n], rng).reshape(()) for n in names])
            return values.to(maps.device)[:, None, None, None]

        return cls(
            m0=maps * sampled(BrainwebTissue.sample_m0),
            t1=1 / sampled(BrainwebTissue.sample_r1),
            t2=1 / sampled(BrainwebTissue.sample_r2),
            t2dash=per_class(t2dash),
            adc=per_class(adc),
            fov=fov,
            **kwargs,  # ty: ignore[invalid-argument-type]
        )

    @property
    def matrix(self) -> SpatialDimension[int]:
        """Voxel grid size (z, y, x)."""
        z, y, x = grid_shape(*self.maps().values())[-3:]
        return SpatialDimension(z, y, x)

    def maps(self) -> dict[str, torch.Tensor | None]:
        """Parameter maps by name, the keyword arguments of `mr1.PDGSignalModel`."""
        return {name: getattr(self, name) for name in MAP_NAMES}

    def voxels(self, csm: CsmData | torch.Tensor | None = None, m0_threshold: float | None = 1e-6) -> Voxels:
        """Flatten the phantom into the voxels to simulate, see `make_voxels`."""
        return make_voxels(self.maps(), self.fov, csm, self.voxel_shape, m0_threshold)
