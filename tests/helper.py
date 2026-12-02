"""Helpers for the tests."""

import dataclasses
import math

import numpy as np
import pytest
import torch

from mr1.pdg import lower
from mr1.seq import RF, Block, Opts, Sequence, TrapezoidGradient, make_block_pulse, make_trapezoid
from mr1.seq.layout import label_values
from mr1.seq.timing import Timing

SYSTEM = Opts(max_grad=math.inf, max_slew=math.inf, rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0)
"""An idealized system: no gradient limits, no dead times."""

N = 16
"""Matrix size of the test sequences."""

DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)]
"""Devices to parametrize tests over."""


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


def disk(n: int = N) -> torch.Tensor:
    """Get a disk-shaped m0 map `(1, n, n)`."""
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing='ij')
    return ((yy**2 + xx**2) < 0.6).float()[None]


def maps(device: str = 'cpu', **changes: torch.Tensor) -> dict[str, torch.Tensor]:
    """Get parameter maps of a disk phantom, with optional changes."""
    values = {'m0': disk(), 't1': torch.tensor(1.0), 't2': torch.tensor(0.1), 't2dash': torch.tensor(0.05)}
    return {name: value.to(device) for name, value in (values | changes).items()}


def correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    """Get the correlation coefficient of two images."""
    return float(torch.corrcoef(torch.stack((a.flatten(), b.flatten())))[0, 1])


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
    """Assert that two sequences have the same blocks, k-space, RF and ADC times, labels and lowered events."""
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
    events, loaded_events = lower(expected), lower(actual)
    assert events.event_counts == loaded_events.event_counts and events.roles == loaded_events.roles
    for name in ('angle', 'event_time', 'gradm', 'adc'):
        torch.testing.assert_close(getattr(loaded_events, name), getattr(events, name), atol=1e-4, rtol=1e-5)
    for name in ('phase', 'adc_phase'):  # wrapped: compare modulo 2π
        difference = getattr(loaded_events, name) - getattr(events, name)
        difference = torch.remainder(difference + math.pi, 2 * math.pi) - math.pi
        torch.testing.assert_close(difference, torch.zeros_like(difference), atol=1e-4, rtol=0)
