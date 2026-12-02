"""Tests for `Sequence.check`: the played gradients and the rules of the Siemens interpreter."""

import math

import numpy as np
import pytest
import torch

from mr1.seq import (
    ArbitraryGradient,
    Block,
    Opts,
    Sequence,
    TrapezoidGradient,
    make_adc,
    make_arbitrary_grad,
    make_label,
    make_rotation,
    make_soft_delay,
    make_trapezoid,
    make_trigger,
)

SYSTEM = Opts(max_grad=30, grad_unit='mT/m', max_slew=120, slew_unit='T/m/s')


def issues(seq: Sequence, interpreter: str | None = 'siemens') -> set[tuple[str, str]]:
    """Get the (event, field) of the issues of `seq.check`."""
    return {(issue.event, issue.field) for issue in seq.check(interpreter)}  # type: ignore[arg-type]


def ramp(first: float, last: float, channel: str = 'x') -> Block:
    """Get a block with an arbitrary gradient from `first` to `last` [Hz/m] over 1 ms."""
    waveform = torch.linspace(first, last, 100, dtype=torch.float64)
    return Block(gx=make_arbitrary_grad(channel, waveform, first=first, last=last, system=SYSTEM))


def test_a_valid_sequence_has_no_issues() -> None:
    gx = make_trapezoid('x', area=1000.0, duration=2e-3, system=SYSTEM)
    adc = make_adc(250, duration=1e-3, delay=gx.rise_time, system=SYSTEM)
    assert Sequence([Block(gx=gx, adc=adc)], system=SYSTEM).check() == []


def test_gradients_are_continuous_and_end_at_zero() -> None:
    assert ('gradients', 'x') in issues(Sequence([ramp(0, 1e6), ramp(2e5, 0)], system=SYSTEM))
    assert issues(Sequence([ramp(0, 1e6), ramp(1e6, 0)], system=SYSTEM)) == set()
    ends = Sequence([ramp(0, 1e6)], system=SYSTEM).check()
    assert [str(issue) for issue in ends] == ['block 0, gradients.x: the sequence ends at 1e+06 Hz/m, not at 0']


def test_continuity_is_checked_after_the_rotation() -> None:
    up, down = ramp(0, 1e6), ramp(1e6, 0)
    rotated = Block(gx=down.gx, rotation=make_rotation(phi=math.pi / 2))  # plays on y
    assert {('gradients', 'x'), ('gradients', 'y')} <= issues(Sequence([up, rotated], system=SYSTEM))
    assert issues(Sequence([up.replace(rotation=rotated.rotation), rotated], system=SYSTEM), None) == set()


def test_gradient_and_slew_limits_on_the_physical_axes() -> None:
    fast = TrapezoidGradient(amplitude=SYSTEM.max_grad, rise_time=1e-5, flat_time=1e-3, fall_time=1e-5, channel='x')
    assert ('gradients', 'x') in issues(Sequence([Block(gx=fast)], system=SYSTEM))
    gx = make_trapezoid('x', amplitude=0.9 * SYSTEM.max_grad, flat_time=1e-3, system=SYSTEM)
    gy = make_trapezoid('y', amplitude=0.9 * SYSTEM.max_grad, flat_time=1e-3, system=SYSTEM)
    assert issues(Sequence([Block(gx=gx, gy=gy)], system=SYSTEM)) == set()
    tilted = Block(gx=gx, gy=gy, rotation=make_rotation(phi=math.pi / 4))  # both onto y: 1.27 max_grad
    assert ('gradients', 'y') in issues(Sequence([tilted], system=SYSTEM))


def test_siemens_adc_rules() -> None:
    def adc_issues(num_samples: int, dwell: float = 1e-6, **definitions: float) -> set[tuple[str, str]]:
        adc = make_adc(num_samples, dwell=dwell, system=SYSTEM)
        seq = Sequence([Block(adc=adc, min_duration=math.ceil(float(adc.end) / 1e-5 + 2) * 1e-5)], system=SYSTEM)
        seq.definitions.update(definitions)  # type: ignore[call-arg]
        return issues(seq)

    assert adc_issues(256) == set()
    assert ('adc', 'num_samples') in adc_issues(255)
    assert ('adc', 'num_samples') in adc_issues(10000)  # more than 8192 without segments
    assert adc_issues(10000, MaxAdcSegmentLength=5000) == set()  # 2 segments of 5 ms
    assert ('adc', 'num_samples') in adc_issues(10002, MaxAdcSegmentLength=5001)  # odd segments
    assert ('adc', 'num_samples') in adc_issues(256, ReadoutOversamplingFactor=3)
    assert ('adc', 'dwell') in adc_issues(256, dwell=2.5e-7 + 5e-10)


def test_siemens_block_and_extension_rules() -> None:
    assert ('block', 'duration') in issues(
        Sequence([Block(min_duration=15e-6)], system=Opts(block_duration_raster=1e-6))
    )
    assert issues(Sequence([Block(min_duration=15e-6)], system=Opts(block_duration_raster=1e-6)), None) == set()
    labelled = Sequence([Block(labels=(make_label('TRID', 1),)), Block(labels=(make_label('TRID', 2),))])
    assert [issue.field for issue in labelled.check()] == ['TRID']  # reported once
    triggers = Block(triggers=(make_trigger('physio1', duration=1e-4), make_trigger('physio2', duration=1e-4)))
    assert ('trigger', 'block') in issues(Sequence([triggers]))
    soft = [Block(soft_delay=make_soft_delay(f'd{i}', default_duration=1e-3)) for i in range(5)]
    assert ('soft_delay', 'num_id') in issues(Sequence(soft))
    fractional = Block(soft_delay=make_soft_delay('te', default_duration=1e-3, factor=0.5))
    assert ('soft_delay', 'factor') in issues(Sequence([fractional]))
    seq = Sequence()
    seq.definitions['TE'] = [1e-3] * 33
    assert ('definitions', 'TE') in issues(seq)


def test_check_rejects_unknown_interpreters() -> None:
    with pytest.raises(ValueError, match='interpreter'):
        Sequence().check('ge')  # type: ignore[arg-type]


def test_steps_in_zero_time_break_the_limits() -> None:
    step = TrapezoidGradient(amplitude=1e5, rise_time=0.0, flat_time=1e-3, fall_time=1e-4, channel='x')
    late_step = step.replace(delay=1e-4)  # a step inside the block
    assert ('gradients', 'x') in issues(Sequence([Block(gx=late_step)], system=SYSTEM))
    spike = TrapezoidGradient(
        amplitude=100 * SYSTEM.max_grad, rise_time=1e-4, flat_time=0.0, fall_time=0.0, channel='x'
    )
    assert ('gradients', 'x') in issues(Sequence([Block(gx=spike)], system=SYSTEM))


def test_spikes_at_one_instant_break_the_limits() -> None:
    peak = 100 * SYSTEM.max_grad
    spike = TrapezoidGradient(amplitude=peak, rise_time=0.0, flat_time=0.0, fall_time=0.0, delay=1e-4, channel='x')
    found = issues(Sequence([Block(gx=spike, min_duration=2e-4)], system=SYSTEM))
    assert ('gradients', 'x') in found


def test_a_gradient_ending_early_ends_at_zero() -> None:
    small = 0.8 * SYSTEM.max_slew * SYSTEM.grad_raster_time  # within the jump allowed between blocks
    early = ArbitraryGradient(
        waveform=torch.tensor([0.0, small]), first=0.0, last=small, time=torch.tensor([0.0, 1e-4]), channel='y'
    )
    alone = issues(Sequence([Block(gy=early, min_duration=2e-4)], system=SYSTEM))
    zero = make_arbitrary_grad('x', torch.zeros(20), first=0, last=0, system=SYSTEM)
    together = issues(Sequence([Block(gx=zero, gy=early, min_duration=2e-4)], system=SYSTEM))
    assert ('gy', 'last') in alone and ('gy', 'last') in together  # the same verdict either way


def test_empty_blocks_do_not_break_continuity() -> None:
    label = Block(labels=(make_label('LIN', 1),))
    assert issues(Sequence([ramp(0, 1e6), label, ramp(1e6, 0)], system=SYSTEM)) == set()


def test_continuity_uses_the_corner_times() -> None:
    late = ArbitraryGradient(  # starts 100 us into the block, delay 0, as a read file can have it
        waveform=torch.tensor([1e6, 0.0]), first=1e6, last=0.0, time=torch.tensor([1e-4, 1.1e-3]), channel='x'
    )
    assert ('gx', 'first') in issues(Sequence([ramp(0, 1e6), Block(gx=late)], system=SYSTEM))


def test_more_siemens_adc_rules() -> None:
    def adc_issues(num_samples: int, dwell: float = 1e-6, system: Opts = SYSTEM, **definitions: float) -> set:
        adc = make_adc(num_samples, dwell=dwell, system=system)
        duration = math.ceil(float(adc.end) / 1e-5 + 2) * 1e-5
        seq = Sequence([Block(adc=adc, min_duration=duration)], system=system)
        seq.definitions.update(definitions)  # type: ignore[call-arg]
        return issues(seq)

    assert ('adc', 'num_samples') in adc_issues(10002, MaxAdcSegmentLength=100)  # no split; no crash
    assert ('adc', 'num_samples') in adc_issues(10000, MaxAdcSegmentLength=10000)  # segments over 8192
    assert ('adc', 'num_samples') in adc_issues(10004, MaxAdcSegmentLength=5002)  # segments of 5.002 ms
    tight = Opts(adc_dead_time=0)
    adc = make_adc(100, dwell=1e-6, system=tight)
    assert ('adc', 'duration') in issues(Sequence([Block(adc=adc, min_duration=1e-4)], system=tight))


def test_more_siemens_extension_rules() -> None:
    def soft(**fields: object) -> set[tuple[str, str]]:
        return issues(Sequence([Block(soft_delay=make_soft_delay('te', default_duration=1e-3).replace(**fields))]))

    assert ('soft_delay', 'num_id') in soft(num_id=-1)
    assert ('soft_delay', 'hint') in soft(hint='x' * 32)
    assert ('soft_delay', 'offset') in soft(offset=2.5e-7)
    seq = Sequence()
    seq.definitions['TE'] = torch.tensor(5e-3)  # type: ignore[typeddict-item]
    assert seq.check() == []


def test_siemens_raster_of_arbitrary_gradients() -> None:
    coarse = Opts(grad_raster_time=20e-6, block_duration_raster=20e-6)
    arbitrary = make_arbitrary_grad('x', torch.zeros(10), first=0, last=0, system=coarse)
    assert ('gradients', 'raster') in issues(Sequence([Block(gx=arbitrary)], system=coarse))
    corners = ArbitraryGradient(
        waveform=torch.zeros(2), first=0.0, last=0.0, time=torch.tensor([0.0, 2e-4]), channel='x'
    )
    assert ('gradients', 'raster') not in issues(Sequence([Block(gx=corners)], system=coarse))


@pytest.mark.cuda
def test_check_on_cuda_with_rotations() -> None:
    up, down = ramp(0, 1e6), ramp(1e6, 0)
    rotation = make_rotation(phi=math.pi / 2)
    seq = Sequence([up.replace(rotation=rotation), down.replace(rotation=rotation)], system=SYSTEM)
    assert seq.to('cuda').check(None) == []


def test_rules_from_the_third_review() -> None:
    nan = ArbitraryGradient(waveform=torch.full((2,), math.nan), first=math.nan, last=math.nan, channel='x')
    assert ('gx', 'waveform') in issues(Sequence([Block(gx=nan, min_duration=1e-4)], system=SYSTEM), None)
    rotated = Sequence([Block(min_duration=1e-4, rotation=make_rotation(phi=1.0))], system=SYSTEM)
    assert ('block', 'rotation') in issues(rotated) and ('block', 'rotation') not in issues(rotated, None)
    adc = make_adc(120, dwell=1e-6, system=SYSTEM)
    modulated = adc.replace(phase_modulation=torch.tensor([0.0, 1.0] * 60))
    assert ('adc', 'phase_modulation') in issues(Sequence([Block(adc=modulated, min_duration=2e-4)], system=SYSTEM))

    def oversampled(factor: float) -> set[tuple[str, str]]:
        seq = Sequence([Block(adc=adc, min_duration=2e-4)], system=SYSTEM)
        seq.definitions['ReadoutOversamplingFactor'] = factor
        return issues(seq)

    assert oversampled(1.2) == set()  # 120 / 1.2 = 100 samples
    assert ('definitions', 'ReadoutOversamplingFactor') in oversampled(0.0)
    wide = Sequence([Block(soft_delay=make_soft_delay('é' * 20, default_duration=1e-3))])
    assert ('soft_delay', 'hint') in issues(wide)  # 40 bytes


def test_rules_from_the_fourth_review() -> None:
    off_raster = Sequence([Block(min_duration=15e-6)])  # off the 10 us block raster of the system
    assert [issue.field for issue in off_raster.check()] == ['duration']  # once, from check_timing
    for value in ([1.0, 2.0], math.nan, 'two'):
        seq = Sequence()
        seq.definitions['ReadoutOversamplingFactor'] = value  # type: ignore[typeddict-item]
        assert ('definitions', 'ReadoutOversamplingFactor') in issues(seq)
    seq = Sequence()
    seq.definitions['MaxAdcSegmentLength'] = 100.5
    assert ('definitions', 'MaxAdcSegmentLength') in issues(seq)


def test_non_finite_times_are_issues() -> None:
    gx = make_trapezoid('x', area=1000.0, duration=2e-3, system=SYSTEM)
    gx.flat_time = gx.flat_time * math.nan
    found = issues(Sequence([Block(gx=gx)], system=SYSTEM))
    assert {('block', 'duration'), ('gx', 'flat_time')} <= found
    from mr2.data import Rotation

    nan_rotation = Rotation.from_quat(torch.full((4,), math.nan, dtype=torch.float64))
    rotated = Block(gx=make_trapezoid('x', area=1000.0, duration=2e-3, system=SYSTEM), rotation=nan_rotation)
    assert ('block', 'rotation') in issues(Sequence([rotated], system=SYSTEM), None)


def test_arbitrary_gradient_times_and_raster() -> None:
    coarse = Opts(grad_raster_time=20e-6, block_duration_raster=20e-6)
    slow = make_arbitrary_grad('x', torch.zeros(10), first=0.0, last=0.0, system=coarse)
    assert ('gx', 'raster_time') in issues(Sequence([Block(gx=slow)], system=SYSTEM), None)
    early = ArbitraryGradient(
        waveform=torch.zeros(2), first=0.0, last=0.0, time=torch.tensor([-1e-4, 1e-4]), channel='x'
    )
    assert ('gx', 'time') in issues(Sequence([Block(gx=early)], system=SYSTEM), None)


def test_siemens_definitions_take_any_real_scalar() -> None:
    for value in (np.int64(2), torch.tensor(2.0), 2):
        seq = Sequence()
        seq.definitions['ReadoutOversamplingFactor'] = value  # type: ignore[typeddict-item]
        assert ('definitions', 'ReadoutOversamplingFactor') not in issues(seq)
    seq = Sequence()
    seq.definitions['ReadoutOversamplingFactor'] = True  # type: ignore[typeddict-item]
    assert ('definitions', 'ReadoutOversamplingFactor') in issues(seq)


def test_triggers_ending_after_a_soft_delay_are_issues() -> None:
    soft = make_soft_delay('TE', default_duration=1e-4)
    block = Block(soft_delay=soft, triggers=(make_trigger('physio1', duration=5e-4),))
    assert ('soft_delay', 'duration') in issues(Sequence([block], system=SYSTEM), None)
