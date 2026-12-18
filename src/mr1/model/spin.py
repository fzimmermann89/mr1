"""Single-spin diagnostic for a Pulseq sequence."""

import numpy as np
import torch

from mr1.pdg.data import Voxels
from mr1.pdg.lowering import lower
from mr1.pdg.pulses import pulse_rotations
from mr1.seq import Sequence
from mr1.seq.rf.profiles import PulseProfile
from mr1.seq.timing import Timing


def _rotations(seq: Sequence, pos: torch.Tensor, offset: float) -> list[PulseProfile]:
    """Evaluate all shaped pulses together so MR1 reuses repeated shapes."""
    one = torch.ones(1, dtype=pos.dtype)
    zero = torch.zeros_like(one)
    field = one.to(torch.complex128)
    spin = Voxels(
        m0=one,
        r1=zero,
        r2=zero,
        r2dash=zero,
        d=zero,
        b0=offset * one,
        b1=field,
        pos=pos[None],
        coil=field[None],
        nyquist=torch.full_like(pos, torch.inf),
        voxel_shape='point',
    )
    a, b = pulse_rotations(lower(seq), spin)
    # Back to Pulseq sign convention, as in mr1.seq.rf.profile.
    return [PulseProfile(u.conj(), v.conj()) for u, v in zip(a[:, 0], b[:, 0], strict=True)]


@torch.no_grad()
def spin_trace(
    seq: Sequence,
    times: torch.Tensor,
    *,
    position: tuple[float, float, float] = (0, 0, 0),
    offset: float = 0,
    t1: float = 1,
    t2: float = 0.08,
    timing: Timing | None = None,
) -> torch.Tensor:
    """Sample a stationary spin at absolute times [s] in Pulseq convention.

    Returns sorted CPU rows (time, Mx, My, Mz) with both sides of each RF
    center included, even if not requested. Position is (x,y,z) in metres,
    offset in Hz and relaxation times in seconds. Shaped rotations act at
    RF centers. This diagnostic uses double precision without autograd.
    """
    timing = seq.timing() if timing is None else timing
    if timing.device.type != 'cpu':
        raise ValueError('Use a CPU sequence for spin_trace')
    if t1 <= 0 or t2 <= 0:
        raise ValueError('Relaxation times must be positive.')
    pos = torch.tensor(position[::-1], dtype=torch.float64)
    pulses = _rotations(seq, pos, offset) if timing.rfs else []
    centers = np.array(
        [
            float(start + b.rf.delay + b.rf.center)
            for start, b in zip(timing.start, seq, strict=True)
            if b.rf is not None
        ]
    )
    if not np.isfinite(centers).all() or np.any(np.diff(centers) < 0):
        raise ValueError('Check RF center times before inspecting spins.')
    end = float(timing.duration.sum())
    query = times.detach().cpu().double().numpy()
    if query.ndim != 1 or not np.isfinite(query).all() or np.any(query < 0) or np.any(query > end + 1e-10):
        raise ValueError('Choose a vector of times within the sequence.')
    grid = np.unique(np.concatenate(([0.0, end], query, centers)))
    cycles = (timing.moments(torch.from_numpy(grid)) @ pos).detach().numpy() + offset * grid
    result = []
    xy, z = 0j, 1.0
    first = 0
    for pulse, last in zip([*pulses, None], [*np.searchsorted(grid, centers), len(grid) - 1], strict=True):
        section = slice(first, last + 1)
        dt = grid[section] - grid[first]
        transverse = xy * np.exp(2j * np.pi * (cycles[section] - cycles[first]) - dt / t2)
        longitudinal = 1 + (z - 1) * np.exp(-dt / t1)
        result.append(np.column_stack((grid[section], transverse.real, transverse.imag, longitudinal)))
        if pulse is not None:
            mxy, mz = pulse.apply(torch.as_tensor(transverse[-1]), torch.as_tensor(longitudinal[-1]))
            xy, z = complex(mxy), float(mz)
        first = last
    return torch.from_numpy(np.concatenate(result))
