"""The benchmark sequences: Cartesian 2D, with k-space on the FFT grid of the voxels.

Each ADC block sets its ``LIN`` label. The sequences are idealized: no gradient limits and no RF or ADC dead times.
"""

import math

import torch

from mr1.seq import (
    ADC,
    RF,
    Block,
    Label,
    Opts,
    Sequence,
    TrapezoidGradient,
    make_adc,
    make_block_pulse,
    make_trapezoid,
    scale_grad,
)

SYSTEM = Opts(max_grad=math.inf, max_slew=math.inf, rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0)
"""No gradient limits, no dead times."""
RAMP = 1e-4
"""Gradient ramp time [s]."""
RF_DURATION = 1e-4
"""Duration of the rectangular pulses [s]."""


def _trapezoid(channel: str, area: float, flat_time: float, ramp: float = RAMP) -> TrapezoidGradient:
    return make_trapezoid(channel, area=area, flat_time=flat_time, rise_time=ramp, system=SYSTEM)


def _pulse(flip_angle: float, phase: float = 0.0, use: str = 'undefined') -> RF:
    return make_block_pulse(flip_angle, duration=RF_DURATION, phase_offset=phase, use=use, system=SYSTEM)


def _readout_gradient(n: int, fov: float, dwell: float) -> TrapezoidGradient:
    """Readout gradient whose flat top moves one k-space step per dwell time."""
    return _trapezoid('x', n / fov + RAMP / (dwell * fov), n * dwell)


def _adc(n: int, dwell: float, phase: float) -> ADC:
    return make_adc(n, dwell=dwell, delay=RAMP, phase_offset=phase, system=SYSTEM)


def _prephaser_area(n: int, fov: float, dwell: float) -> float:
    """Readout prephaser area that puts sample i at k = (i - n/2) / fov."""
    amplitude = 1 / (fov * dwell)
    return -(n / 2 + 0.5) / fov - amplitude * RAMP / 2


def flash(
    n: int = 64,
    fov: float = 0.2,
    flip_angle: float = math.radians(10),
    dwell: float = 1e-5,
    slice_thickness: float = 5e-3,
) -> Sequence:
    """RF- and gradient-spoiled 2D FLASH with linear phase encoding."""
    readout = _readout_gradient(n, fov, dwell)
    blocks = []
    for line in range(n):
        ky = (line - n // 2) / fov
        phase = math.radians(0.5 * 117 * (line**2 + line + 2) % 360)  # RF spoiling: pulse and ADC differ per line
        blocks += [
            Block.from_events(_pulse(flip_angle, phase, use='excitation')),
            Block.from_events(_trapezoid('x', _prephaser_area(n, fov, dwell), 8e-4), _trapezoid('y', ky, 8e-4)),
            Block.from_events(readout, _adc(n, dwell, phase), Label('LIN', line)),
            Block.from_events(_trapezoid('x', 4 * n / fov, 1.8e-3), _trapezoid('y', -ky, 1.8e-3)),
        ]
    return Sequence(blocks, definitions={'FOV': [fov, fov, slice_thickness]})


def bssfp(
    n: int = 64,
    fov: float = 0.2,
    flip_angle: float = math.radians(30),
    dummies: int = 10,
    dwell: float = 1e-5,
    slice_thickness: float = 5e-3,
) -> Sequence:
    """Balanced SSFP with alternating pulse phase, an α/2 preparation and dummy repetitions."""
    prephaser = _prephaser_area(n, fov, dwell)
    gradient_time = 8e-4
    readout = _readout_gradient(n, fov, dwell)
    prephase = _trapezoid('x', prephaser, gradient_time)
    rewind = _trapezoid('x', -prephaser - float(readout.area), gradient_time)
    # The pulse phase alternates between two RF and two ADC events.
    pulses = [_pulse(flip_angle, phase, use='excitation') for phase in (0.0, math.pi)]
    adcs = [_adc(n, dwell, phase) for phase in (0.0, math.pi)]
    blocks = []
    for line in range(-dummies, n):
        ky = (max(line, 0) - n // 2) / fov
        parity = (line + dummies) % 2
        imaging = line >= 0
        blocks += [
            Block.from_events(pulses[parity]),
            Block.from_events(prephase, _trapezoid('y', ky, gradient_time)),
            Block.from_events(readout, adcs[parity] if imaging else None, Label('LIN', line) if imaging else None),
            Block.from_events(rewind, _trapezoid('y', -ky, gradient_time)),
        ]
    tr = float(torch.stack([b.duration for b in blocks[:4]]).sum())
    raster = SYSTEM.block_duration_raster
    prep_delay = round((tr / 2 - RF_DURATION) / raster) * raster
    preparation = [
        Block.from_events(_pulse(flip_angle / 2, math.pi, use='preparation')),
        Block.from_events(min_duration=prep_delay),
    ]
    return Sequence(preparation + blocks, definitions={'FOV': [fov, fov, slice_thickness]})


def tse(
    n: int = 64, fov: float = 0.2, echo_spacing: float = 10e-3, dwell: float = 1e-5, slice_thickness: float = 5e-3
) -> Sequence:
    """Single-shot CPMG turbo spin echo with crushers and linear phase encoding.

    The readout moment between refocusing pulses starts and ends
    mirror-symmetric, so every echo refocuses; echoes form in the middle of
    the readouts.
    """
    dk = 1 / fov
    readout = _readout_gradient(n, fov, dwell)
    adc = _adc(n, dwell, 0.0)
    readout_area, readout_time = float(readout.area), float(readout.end)
    raster = SYSTEM.grad_raster_time
    gap = (echo_spacing - RF_DURATION - readout_time) / 2
    flat = round((gap - 2 * RAMP) / raster) * raster
    if flat < 0:
        raise ValueError(f'echo_spacing {echo_spacing} s is too short for the readout')
    crusher = _trapezoid('z', 4 * n * dk, flat)
    refocusing = Block.from_events(_pulse(math.pi, 0.0, use='refocusing'))
    prephase_time = round((echo_spacing / 2 - RF_DURATION - 2 * RAMP) / raster) * raster
    if prephase_time < 0:
        raise ValueError(f'echo_spacing {echo_spacing} s is too short for prephasing')
    blocks = [
        Block.from_events(_pulse(math.pi / 2, math.pi / 2, use='excitation')),
        Block.from_events(
            _trapezoid('x', readout_area / 2 + dk / 2, prephase_time), _trapezoid('z', 4 * n * dk, prephase_time)
        ),
    ]
    post_readout = _trapezoid('x', dk, flat)
    for line in range(n):
        ky = (line - n // 2) * dk
        blocks += [
            refocusing,
            Block.from_events(_trapezoid('y', ky, flat), crusher),
            Block.from_events(readout, adc, Label('LIN', line)),
            Block.from_events(post_readout, _trapezoid('y', -ky, flat), crusher),
        ]
    return Sequence(blocks, definitions={'FOV': [fov, fov, slice_thickness]})


def epi(
    n: int = 64,
    fov: float = 0.2,
    flip_angle: float = math.radians(90),
    dwell: float = 1e-5,
    slice_thickness: float = 5e-3,
) -> Sequence:
    """Single-shot gradient-echo EPI: one excitation, ``n`` readouts of alternating polarity.

    Each readout is its own ADC block with a ``LIN`` label; odd lines run
    backwards in k_x (the trajectory says so; data are not reversed).
    """
    dk = 1 / fov
    readout = _readout_gradient(n, fov, dwell)
    reversed_readout = scale_grad(readout, -1)
    blip = _trapezoid('y', dk, 5e-5, 5e-5)
    blocks = [
        Block.from_events(_pulse(flip_angle, use='excitation')),
        Block.from_events(_trapezoid('x', _prephaser_area(n, fov, dwell), 4e-4), _trapezoid('y', -(n // 2) * dk, 4e-4)),
    ]
    for line in range(n):
        gradient = readout if line % 2 == 0 else reversed_readout
        blocks += [Block.from_events(gradient, _adc(n, dwell, 0.0), Label('LIN', line)), Block.from_events(blip)]
    return Sequence(blocks, definitions={'FOV': [fov, fov, slice_thickness]})
