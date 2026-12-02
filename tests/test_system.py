"""Tests for `mr1.seq.system` and `Sequence.snap`: rounding to the rasters, continuous rasters and snapping."""

import pytest
import torch

import mr1.library
from mr1.seq import (
    Block,
    Opts,
    Sequence,
    make_adc,
    make_arbitrary_grad,
    make_block_pulse,
    make_sinc_pulse,
    make_trapezoid,
    round_to_raster,
)
from mr1.seq.pulseq import format_sequence, parse


def test_numbers_round_to_the_raster() -> None:
    assert round_to_raster(23e-6, 10e-6) == pytest.approx(20e-6)
    assert round_to_raster(23e-6, 10e-6, 'ceil') == pytest.approx(30e-6)
    assert round_to_raster(27e-6, 10e-6, 'floor') == pytest.approx(20e-6)
    assert round_to_raster(3 * 0.1, 0.1, 'ceil') == pytest.approx(0.3)  # 3.0000000000000004 steps: no extra step
    assert round_to_raster(0.7, 0.1, 'floor') == pytest.approx(0.7)  # 6.999999999999999 steps: no step less
    assert round_to_raster(23e-6, None) == 23e-6 and isinstance(round_to_raster(1, 1e-5), float)
    with pytest.raises(ValueError, match='rounding method'):
        round_to_raster(1e-3, 1e-5, 'up')  # type: ignore[arg-type]


@pytest.mark.parametrize('method', ['round', 'ceil', 'floor'])
def test_tensors_round_with_a_straight_through_gradient(method: str) -> None:
    value = torch.tensor(23.4e-6, dtype=torch.float64, requires_grad=True)
    rounded = round_to_raster(value, 10e-6, method)  # type: ignore[arg-type]
    assert float(rounded.detach()) == pytest.approx(round_to_raster(23.4e-6, 10e-6, method))  # type: ignore[arg-type]
    (gradient,) = torch.autograd.grad(3 * rounded, value)
    assert float(gradient) == 3.0
    assert round_to_raster(value, None) is value


def test_float32_tensors_round_in_float64() -> None:
    late = torch.tensor(10.0 + 7e-6, dtype=torch.float32)  # float32 resolves about 1 us at 10 s
    rounded = round_to_raster(late, 1e-6)
    assert rounded.dtype == torch.float64
    assert float(rounded) == pytest.approx(round_to_raster(float(late), 1e-6), abs=1e-12)


CONTINUOUS = Opts.continuous(max_grad=30, grad_unit='mT/m', max_slew=120, slew_unit='T/m/s')
"""Limits without rasters."""
SYSTEM = Opts(max_grad=30, grad_unit='mT/m', max_slew=120, slew_unit='T/m/s')


def continuous_flash(times: dict[str, torch.Tensor]) -> Sequence:
    """Get one FLASH repetition built without rasters from `times` [s]."""
    rf, gz, gzr = make_sinc_pulse(
        0.3, duration=times['rf'], dwell=2e-6, slice_thickness=5e-3, return_gz=True, system=CONTINUOUS
    )
    gx = make_trapezoid('x', flat_area=64 / 0.2, flat_time=times['readout'], system=CONTINUOUS)
    adc = make_adc(64, duration=times['readout'], delay=gx.rise_time, system=CONTINUOUS)
    seq = Sequence(system=CONTINUOUS)
    seq.add_block(rf, gz)
    seq.add_block(gzr, make_trapezoid('x', area=-gx.area / 2, system=CONTINUOUS))
    seq.add_block(gx, adc)
    seq.add_block(min_duration=times['tr'])
    seq.definitions['FOV'] = [0.2, 0.2, 5e-3]
    return seq


def test_continuous_rasters_do_not_round() -> None:
    assert CONTINUOUS.rasters is None and SYSTEM.rasters == (100e-9, 1e-6, 10e-6, 10e-6)
    with pytest.raises(ValueError, match='positive or None'):
        Opts(grad_raster_time=0)
    grad = make_trapezoid('x', amplitude=1e5, flat_time=1.2345e-4, system=CONTINUOUS)
    assert float(grad.rise_time) == pytest.approx(1e5 / CONTINUOUS.max_slew)  # not on a raster
    assert float(make_block_pulse(0.5, duration=1.2345e-4, system=CONTINUOUS).duration) == pytest.approx(1.2345e-4)
    with pytest.raises(ValueError, match='give the dwell'):
        make_sinc_pulse(0.5, duration=1e-3, system=CONTINUOUS)
    with pytest.raises(ValueError, match='give the dwell'):
        make_arbitrary_grad('x', torch.zeros(4), system=CONTINUOUS)
    seq = continuous_flash(
        {'rf': torch.tensor(1.2345e-3), 'readout': torch.tensor(1.1111e-3), 'tr': torch.tensor(1e-2)}
    )
    assert seq.check_timing() == []
    with pytest.raises(ValueError, match='snap'):
        format_sequence(seq)


def test_snap_puts_times_on_the_rasters_with_gradients() -> None:
    times = {name: torch.tensor(t, dtype=torch.float64, requires_grad=True) for name, t in
             [('rf', 1.2345e-3), ('readout', 1.1111e-3), ('tr', 1.00003e-2)]}  # fmt: skip
    seq = continuous_flash(times)
    snapped = seq.snap(SYSTEM)
    assert snapped.system is SYSTEM and snapped.check(None) == []
    assert len(parse(format_sequence(snapped))) == len(seq)
    assert float(snapped[0].rf.duration.detach()) == pytest.approx(1.234e-3)
    torch.testing.assert_close(float(snapped[2].gx.area.detach()), float(seq[2].gx.area.detach()))  # area kept
    (gradient,) = torch.autograd.grad(snapped.duration, times['tr'])
    assert float(gradient) == 1.0  # straight through the rounding of the TR block


def test_snap_keeps_times_on_the_rasters_and_sharing() -> None:
    seq = mr1.library.epi2d_fid()
    assert format_sequence(seq.snap()) == format_sequence(seq)
    repeated = Sequence([Block(gx=make_trapezoid('x', area=100.0, duration=1.234e-3, system=CONTINUOUS))] * 3)
    snapped = repeated.snap(SYSTEM)
    assert snapped[0] is snapped[1] is snapped[2] and snapped[0] is not repeated[0]
