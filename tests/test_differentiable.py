"""Tests that the event constructors keep tensor times differentiable, with straight-through raster rounding."""

import math

import pytest
import torch

import mr1.seq as pp
from mr1.seq import Opts

SYSTEM = Opts(max_grad=30, grad_unit='mT/m', max_slew=120, slew_unit='T/m/s')


def leaf(value: float) -> torch.Tensor:
    """Get a float64 tensor that requires gradients."""
    return torch.tensor(value, dtype=torch.float64, requires_grad=True)


def derivative(output: torch.Tensor, value: torch.Tensor) -> float:
    """Get d output / d value; 0 if the output does not depend on the value."""
    (gradient,) = torch.autograd.grad(output, value, retain_graph=True, allow_unused=True)
    return 0.0 if gradient is None else float(gradient)


def test_trapezoid_times_and_areas() -> None:
    area, duration = leaf(1000.0), leaf(2.345e-3)
    grad = pp.make_trapezoid('x', area=area, duration=duration, system=SYSTEM)
    assert derivative(grad.area, area) == pytest.approx(1.0)  # the area is kept exactly
    assert derivative(grad.area, duration) == pytest.approx(0.0, abs=1e-6)
    assert derivative(grad.rise_time + grad.flat_time + grad.fall_time, duration) == pytest.approx(1.0)
    amplitude = leaf(5e5)
    ramped = pp.make_trapezoid('x', amplitude=amplitude, flat_time=1e-3, system=SYSTEM)
    assert derivative(ramped.rise_time, amplitude) == pytest.approx(1 / SYSTEM.max_slew)  # through the ceil
    delay = leaf(1.234e-4)
    assert derivative(pp.make_trapezoid('x', area=100.0, delay=delay, system=SYSTEM).end, delay) == 1.0


@pytest.mark.parametrize('value', [0.0, 1000.0, 1e5])
def test_shortest_trapezoid_has_finite_derivatives(value: float) -> None:
    """Also at area 0, where the square root of the shortest ramp has no derivative."""
    area = leaf(value)
    grad = pp.make_trapezoid('x', area=area, system=SYSTEM)
    for time in (grad.rise_time, grad.flat_time, grad.amplitude):
        assert math.isfinite(derivative(time, area))
    if value:
        assert derivative(grad.area, area) == pytest.approx(1.0)


def test_adc_trigger_and_delay_times() -> None:
    duration, delay = leaf(1.28e-3), leaf(2e-4)
    adc = pp.make_adc(128, duration=duration, delay=delay, system=SYSTEM)
    assert derivative(adc.dwell, duration) == pytest.approx(1 / 128)
    assert derivative(adc.end, delay) == 1.0
    early = leaf(1e-6)  # below the ADC dead time: raised to it, so it no longer counts
    with pytest.warns(UserWarning, match='dead time'):
        assert derivative(pp.make_adc(10, dwell=1e-5, delay=early, system=SYSTEM).delay, early) == 0.0
    length = leaf(2e-3)
    assert derivative(pp.make_trigger('osc0', duration=length, system=SYSTEM).end, length) == 1.0


def test_pulse_durations() -> None:
    duration = leaf(1.0e-3)
    block = pp.make_block_pulse(math.pi / 2, duration=duration, system=SYSTEM)
    assert derivative(block.duration, duration) == 1.0
    assert derivative(block.flip_angle, duration) == pytest.approx(0.0, abs=1e-6)  # scaled to the flip angle
    rf, gz, _ = pp.make_sinc_pulse(math.pi / 2, duration=duration, slice_thickness=5e-3, return_gz=True, system=SYSTEM)
    assert derivative(rf.duration, duration) == pytest.approx(1.0)
    assert derivative(rf.flip_angle, duration) == pytest.approx(0.0, abs=1e-6)
    assert derivative(gz.flat_time, duration) == 1.0
    adiabatic = pp.make_adiabatic_pulse('hypsec', duration=duration, system=SYSTEM)
    assert derivative(adiabatic.duration, duration) == pytest.approx(1.0)
    dwell = leaf(2e-6)
    arbitrary = pp.make_arbitrary_rf(torch.ones(100), math.pi / 2, dwell=dwell, system=SYSTEM)
    assert derivative(arbitrary.duration, dwell) == 100.0


def test_slice_select_delay_follows_the_pulse_delay() -> None:
    delay = leaf(5e-4)  # after the ramp of the slice-select gradient
    rf, gz, _ = pp.make_sinc_pulse(
        math.pi / 2, duration=1e-3, delay=delay, slice_thickness=5e-3, return_gz=True, system=SYSTEM
    )
    assert derivative(gz.delay, delay) == 1.0 and derivative(rf.delay, delay) == 1.0


def test_extended_trapezoid_area_duration() -> None:
    area, duration = leaf(500.0), leaf(1.2e-3)
    grad = pp.make_extended_trapezoid_area('x', area=area, first=0.0, last=0.0, duration=duration, system=SYSTEM)
    assert derivative(grad.area, area) == pytest.approx(1.0)
    assert derivative(grad.duration, duration) == pytest.approx(1.0)
    assert derivative(grad.area, duration) == pytest.approx(0.0, abs=1e-6)


def test_align_and_split_keep_times() -> None:
    duration = leaf(2e-3)
    long = pp.make_trapezoid('x', area=100.0, duration=duration, system=SYSTEM)
    short = pp.make_adc(10, dwell=1e-5, system=SYSTEM)
    _, right = pp.align(left=long, right=short)
    assert derivative(right.delay, duration) == 1.0  # the right-aligned ADC moves with the longest event
    amplitude = leaf(1e5)
    whole = pp.make_trapezoid('x', amplitude=amplitude, flat_time=1e-3, rise_time=1e-4, system=SYSTEM)
    first, second = pp.split_gradient_at(whole, 5e-4, system=SYSTEM)
    assert derivative(first.area + second.area, amplitude) == pytest.approx(float(whole.area.detach()) / 1e5)


def test_sequences_with_differentiable_times_check_write_and_simulate() -> None:
    """Checks, the writer and the PDG lowering take tensors that require gradients without warnings."""
    from mr1.pdg import lower
    from mr1.seq.pulseq import format_sequence, parse

    times = {name: leaf(value) for name, value in [('rf', 1e-3), ('flat', 1.28e-3), ('delay', 2e-4), ('tr', 1e-2)]}
    rf, gz, gzr = pp.make_sinc_pulse(
        math.pi / 6, duration=times['rf'], slice_thickness=5e-3, return_gz=True, system=SYSTEM, use='excitation'
    )
    gx = pp.make_trapezoid('x', flat_area=64 / 0.2, flat_time=times['flat'], system=SYSTEM)
    adc = pp.make_adc(64, duration=times['flat'], delay=gx.rise_time, system=SYSTEM)
    pre = pp.make_trapezoid('x', area=-gx.area / 2, delay=times['delay'], system=SYSTEM)
    seq = pp.Sequence(system=SYSTEM)
    seq.add_block(rf, gz)
    seq.add_block(gzr, pre)
    seq.add_block(gx, adc, pp.make_label('LIN', 0))
    seq.add_block(min_duration=times['tr'])
    seq.definitions['FOV'] = [0.2, 0.2, 5e-3]
    assert seq.check() == []
    assert len(parse(format_sequence(seq))) == 4
    events = lower(seq)
    assert all(math.isfinite(derivative(events.event_time.sum(), t)) for t in times.values())
    assert derivative(seq.duration, times['tr']) == 1.0
