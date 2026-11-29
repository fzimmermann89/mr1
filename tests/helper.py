"""Helpers for the tests."""

import dataclasses
import math

import numpy as np
import torch

from mr1.seq import RF, Block, Opts, Sequence, TrapezoidGradient, make_block_pulse, make_trapezoid
from mr1.seq.layout import label_values
from mr1.seq.timing import Timing

SYSTEM = Opts(max_grad=math.inf, max_slew=math.inf)
"""An idealized system: no gradient limits, no dead times."""

N = 16
"""Matrix size of the test sequences."""


def pulse(
    flip_angle: float | torch.Tensor,
    duration: float,
    phase_offset: float = 0.0,
    delay: float = 0.0,
    use: str = 'undefined',
) -> RF:
    """Get a rectangular pulse without dead times."""
    return make_block_pulse(
        flip_angle, delay=delay, duration=duration, phase_offset=phase_offset, use=use, system=SYSTEM
    )


def trapezoid(
    area: float | torch.Tensor, flat_time: float, ramp: float = 1e-4, delay: float = 0.0
) -> TrapezoidGradient:
    """Get a trapezoid with symmetric ramps, without gradient limits."""
    return make_trapezoid('x', area=area, flat_time=flat_time, rise_time=ramp, delay=delay, system=SYSTEM)


def excitation() -> Block:
    """Get a block with a 90° excitation pulse."""
    return Block.from_events(pulse(math.pi / 2, 1e-4, use='excitation'))


def pypulseq_waveform(grad: object, times: np.ndarray) -> np.ndarray:
    """Get the played waveform of a pypulseq gradient at times after the block start [Hz/m]."""
    if grad.type == 'trap':  # type: ignore[attr-defined]
        g = grad
        corners = np.cumsum([g.delay, g.rise_time, g.flat_time, g.fall_time])  # type: ignore[attr-defined]
        return np.interp(times, corners, [0, g.amplitude, g.amplitude, 0], left=0, right=0)  # type: ignore[attr-defined]
    corners = np.concatenate(([0], grad.tt, [grad.shape_dur])) + grad.delay  # type: ignore[attr-defined]
    values = np.concatenate(([grad.first], grad.waveform, [grad.last]))  # type: ignore[attr-defined]
    return np.interp(times, corners, values, left=0, right=0)


def assert_same_sequence(expected: Sequence, actual: Sequence) -> None:
    """Assert that two sequences have the same blocks, k-space, RF and ADC times and labels."""
    assert len(expected) == len(actual)
    torch.testing.assert_close(Timing(actual).duration, Timing(expected).duration)
    torch.testing.assert_close(actual.calculate_kspace().k_adc, expected.calculate_kspace().k_adc, atol=1e-4, rtol=1e-5)
    for times, other in ((expected.rf_times(), actual.rf_times()), (expected.adc_times(), actual.adc_times())):
        for field in dataclasses.fields(times):
            value, loaded = getattr(times, field.name), getattr(other, field.name)
            if value.ndim == 2:  # offsets: frequency and phase, which is compared modulo 2π
                value, loaded = value.clone(), loaded.clone()
                loaded[1] = torch.remainder(loaded[1] - value[1] + math.pi, 2 * math.pi) - math.pi
                value[1] = 0
            torch.testing.assert_close(loaded, value, atol=1e-4, rtol=1e-5)
    adcs = [i for i, block in enumerate(expected) if block.adc is not None]
    labels, loaded_labels = label_values(expected, adcs), label_values(actual, adcs)
    assert labels.keys() == loaded_labels.keys()
    assert all(torch.equal(labels[k], loaded_labels[k]) for k in labels)
