"""An independent float64 isochromat reference for the tests.

Steps point isochromats through the block sequence on a fine time grid, in time
order: relaxation for half a step, the exact rotation about the effective field
of RF, gradient and off-resonance, relaxation for the other half. No phase
graph, no events, no pulse centers. Only the waveform evaluation (RF samples,
gradient moments, ADC times) comes from `mr1.pdg.lowering`.
"""

import math

import torch

from mr1.pdg import lowering
from mr1.seq import Sequence


def _rotate(m: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Rotate vectors `(..., 3)` right-handed about the rotation vectors ``omega`` [rad] (Rodrigues)."""
    angle = omega.norm(dim=-1, keepdim=True)
    axis = omega / torch.where(angle > 0, angle, 1)
    cos, sin = torch.cos(angle), torch.sin(angle)
    return m * cos + torch.cross(axis, m, dim=-1) * sin + axis * (axis * m).sum(-1, keepdim=True) * (1 - cos)


def simulate(
    seq: Sequence,
    pos: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    t1: float,
    t2: float,
    step: float = 1e-6,
) -> torch.Tensor:
    """Get the transverse magnetization ``Mx + i My`` of each isochromat at every ADC sample, `(samples, voxels)`.

    Parameters
    ----------
    seq
        The sequence; RF cells, ADC samples and block starts must lie on the grid of ``step``.
    pos
        Positions [m] `(voxels, 3)`, (z, y, x) order.
    b0
        Off-resonance [Hz] `(voxels,)`.
    b1
        Complex relative transmit field `(voxels,)`.
    t1, t2
        Relaxation times [s].
    step
        Time step [s].
    """
    timing = lowering.Timing(seq)
    start = timing.start
    total = float(start[-1] + timing.duration[-1])
    steps = round(total / step)
    edges = torch.arange(steps + 1, dtype=torch.float64) * step
    moment = timing.moments(edges).diff(dim=0)

    rf = torch.zeros(steps, dtype=torch.complex128)
    *_, pulse_shapes = lowering.pulses(timing, seq.larmor_frequency, None)
    rotation, counts = pulse_shapes.rotation, pulse_shapes.counts
    cell = 0
    for block, pulse, count in zip(timing.rf_blocks, timing.rfs, counts, strict=True):
        first = float(start[block] + pulse.delay) / step
        assert abs(first - round(first)) < 1e-6 and abs(float(pulse.dwell) - step) < 1e-12, 'RF off the time grid'
        rf[round(first) : round(first) + count] = rotation[cell : cell + count]
        cell += count

    adc_time, adc_phase, _ = lowering.adc_samples(timing, seq.larmor_frequency)
    sample_step = adc_time.double() / step
    assert torch.allclose(sample_step, sample_step.round(), atol=1e-6), 'ADC samples off the time grid'
    sample_at = {int(i): k for k, i in enumerate(sample_step.round().long().tolist())}

    m = torch.zeros(len(pos), 3, dtype=torch.float64)
    m[:, 2] = 1
    decay = torch.tensor([math.exp(-step / 2 / t2), math.exp(-step / 2 / t2), math.exp(-step / 2 / t1)])
    regrowth = torch.tensor([0.0, 0.0, 1 - math.exp(-step / 2 / t1)])
    out = torch.zeros(len(adc_time), len(pos), dtype=torch.complex128)
    pos, b0, b1 = pos.double(), b0.double(), b1.to(torch.complex128)
    for i in range(steps + 1):
        if i in sample_at:
            k = sample_at[i]
            out[k] = torch.complex(m[:, 0], m[:, 1]) * torch.exp(1j * adc_phase[k].double())
        if i == steps:
            break
        field = rf[i] * b1
        # Precession exp(-2πi f t) of Mx + i My is a right-handed rotation by -2π f t about z.
        z = -2 * math.pi * (moment[i] @ pos.T + b0 * step)
        m = m * decay + regrowth
        m = _rotate(m, torch.stack((field.real, field.imag, z), -1))
        m = m * decay + regrowth
    return out


def simulate_pulseq(
    seq: Sequence,
    pos: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    step: float = 1e-6,
) -> torch.Tensor:
    """Get the demodulated signal of each isochromat at every ADC sample as Pulseq defines it, `(samples, voxels)`.

    Reads the RF and ADC events directly, not through `mr1.pdg.lowering`: spins precess right-handed, as
    ``exp(+2πi (f t + k·r))``; a pulse is ``signal · exp(i (phase_offset + 2π f t))`` with ``t`` from the start of
    its shape, times ``b1``; the receiver multiplies by ``exp(-i (phase_offset + modulation + 2π f t))`` with
    ``t`` from the start of the ADC. No relaxation. This is the sense of raw scanner data; mr1 returns
    ``-i`` times its conjugate. Only the gradient moments come from `mr1.pdg.lowering`.

    Parameters
    ----------
    seq
        The sequence; RF samples on their raster (no time shape), and RF cells, ADC samples and block starts
        on the grid of ``step``.
    pos
        Positions [m] `(voxels, 3)`, (z, y, x) order.
    b0
        Off-resonance [Hz] `(voxels,)`.
    b1
        Complex relative transmit field `(voxels,)`.
    step
        Time step [s].
    """
    timing = lowering.Timing(seq)
    start = timing.start
    steps = round(float(start[-1] + timing.duration[-1]) / step)
    moment = timing.moments(torch.arange(steps + 1, dtype=torch.float64) * step).diff(dim=0)
    rf = torch.zeros(steps, dtype=torch.complex128)
    for block, pulse in zip(timing.rf_blocks, timing.rfs, strict=True):
        assert not pulse.explicit, 'RF with a time shape'
        first, dwell = float(start[block] + pulse.delay) / step, float(pulse.dwell)
        cells = round(dwell / step)
        assert abs(first - round(first)) < 1e-6 and abs(cells * step - dwell) < 1e-12, 'RF off the time grid'
        frequency, phase = (float(x) for x in pulse.offsets(seq.larmor_frequency))
        time = (torch.arange(len(pulse.signal), dtype=torch.float64) + 0.5) * dwell
        samples = pulse.signal.to(torch.complex128) * torch.exp(1j * (phase + 2 * math.pi * frequency * time))
        rf[round(first) : round(first) + cells * len(samples)] = (2 * math.pi * step * samples).repeat_interleave(cells)
    sample_at: dict[int, int] = {}
    demodulation = []
    for block, adc in zip(timing.adc_index.tolist(), timing.adcs, strict=True):
        frequency, phase = (float(x) for x in adc.offsets(seq.larmor_frequency))
        since_start = (torch.arange(adc.num_samples, dtype=torch.float64) + 0.5) * float(adc.dwell)
        modulation = 0.0 if adc.phase_modulation is None else adc.phase_modulation.double()
        at = (float(start[block] + adc.delay) + since_start) / step
        assert torch.allclose(at, at.round(), atol=1e-6), 'ADC samples off the time grid'
        for i in at.round().long().tolist():
            sample_at[i] = len(sample_at)
        demodulation.append(torch.exp(-1j * (phase + modulation + 2 * math.pi * frequency * since_start)))
    receiver = torch.cat(demodulation)
    m = torch.zeros(len(pos), 3, dtype=torch.float64)
    m[:, 2] = 1
    out = torch.zeros(len(receiver), len(pos), dtype=torch.complex128)
    pos, b0, b1 = pos.double(), b0.double(), b1.to(torch.complex128)
    for i in range(steps + 1):
        if i in sample_at:
            k = sample_at[i]
            out[k] = torch.complex(m[:, 0], m[:, 1]) * receiver[k]
        if i == steps:
            break
        field = rf[i] * b1
        m = _rotate(m, torch.stack((field.real, field.imag, 2 * math.pi * (moment[i] @ pos.T + b0 * step)), -1))
    return out
