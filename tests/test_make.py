"""Tests for the pypulseq-style constructors and helpers, against pypulseq itself."""

import math
from collections.abc import Callable

import numpy as np
import pypulseq as pp
import pytest
import torch

import mr1.seq as ms
from tests.helper import pypulseq_waveform

SYSTEM = {'max_grad': 32, 'grad_unit': 'mT/m', 'max_slew': 130, 'slew_unit': 'T/m/s', 'rf_dead_time': 100e-6}
OURS, THEIRS = (
    ms.Opts(**SYSTEM, rf_ringdown_time=30e-6, adc_dead_time=10e-6),
    pp.Opts(**SYSTEM, rf_ringdown_time=30e-6, adc_dead_time=10e-6),
)
TIMES = np.linspace(0, 12e-3, 4001)


def assert_same_gradient(ours: ms.TrapezoidGradient | ms.ArbitraryGradient, theirs: object) -> None:
    """Assert the same channel, duration and played waveform."""
    assert ours.channel == theirs.channel  # type: ignore[attr-defined]
    assert float(ours.end) == pytest.approx(pp.calc_duration(theirs), abs=1e-9)
    np.testing.assert_allclose(
        ours.sample(torch.tensor(TIMES)).numpy(), pypulseq_waveform(theirs, TIMES), atol=0.1, rtol=1e-4
    )


def assert_same_rf(ours: ms.RF, theirs: object) -> None:
    """Assert the same samples, times, center, delay and duration."""
    np.testing.assert_allclose(ours.signal.numpy(), theirs.signal, rtol=1e-6, atol=1e-6)  # type: ignore[attr-defined]
    np.testing.assert_allclose(ours.sample_times.numpy(), theirs.t, atol=1e-12)  # type: ignore[attr-defined]
    for name in ('center', 'delay', 'dead_time', 'ringdown_time', 'phase_offset', 'freq_offset'):
        assert float(getattr(ours, name)) == pytest.approx(float(getattr(theirs, name)), abs=1e-12), name
    assert float(ours.duration) == pytest.approx(theirs.shape_dur, abs=1e-12)  # type: ignore[attr-defined]
    assert float(ours.end) == pytest.approx(pp.calc_duration(theirs), abs=1e-12)


TRAPEZOIDS = [
    {'area': 1000.0},
    {'area': -40.0},
    {'area': 1000.0, 'duration': 3e-3},
    {'area': 1000.0, 'duration': 3e-3, 'rise_time': 3e-4},
    {'area': 500.0, 'flat_time': 1e-3, 'rise_time': 2e-4},
    {'amplitude': 5e5, 'duration': 2e-3},
    {'amplitude': -5e5, 'flat_time': 1e-3},
    {'flat_area': 400.0, 'flat_time': 2e-3},
    {'area': 300.0, 'delay': 1e-4},
]


@pytest.mark.parametrize('kwargs', TRAPEZOIDS, ids=[str(k) for k in TRAPEZOIDS])
def test_make_trapezoid(kwargs: dict) -> None:
    assert_same_gradient(ms.make_trapezoid('y', system=OURS, **kwargs), pp.make_trapezoid('y', system=THEIRS, **kwargs))


RF_CASES: dict[str, Callable[[object, object], tuple]] = {
    'block': lambda m, s: (m.make_block_pulse(math.radians(90), duration=1e-3, system=s, use='excitation'),),
    'sinc': lambda m, s: (m.make_sinc_pulse(0.5, duration=2e-3, apodization=0.5, center_pos=0.3, system=s),),
    'sinc gz': lambda m, s: m.make_sinc_pulse(0.5, duration=2e-3, slice_thickness=3e-3, return_gz=True, system=s),
    'gauss': lambda m, s: (m.make_gauss_pulse(0.5, duration=2e-3, system=s),),
    'gauss gz': lambda m, s: m.make_gauss_pulse(0.5, duration=2e-3, slice_thickness=3e-3, return_gz=True, system=s),
    'hypsec': lambda m, s: (m.make_adiabatic_pulse('hypsec', duration=10e-3, system=s),),
    'wurst gz': lambda m, s: m.make_adiabatic_pulse(
        'wurst', bandwidth=4000, duration=8e-3, slice_thickness=0.01, return_gz=True, system=s
    ),
    'arbitrary': lambda m, s: (m.make_arbitrary_rf(np.hanning(200) * np.exp(0.3j * np.arange(200)), 0.4, system=s),),
    'arbitrary gz': lambda m, s: m.make_arbitrary_rf(
        np.hanning(200), 0.4, dwell=1e-5, bandwidth=2000, slice_thickness=4e-3, return_gz=True, system=s
    ),
}


@pytest.mark.parametrize('name', RF_CASES)
def test_rf_pulses(name: str) -> None:
    ours, theirs = RF_CASES[name](ms, OURS), RF_CASES[name](pp, THEIRS)
    assert_same_rf(ours[0], theirs[0])
    if name == 'wurst gz':
        # pypulseq's make_adiabatic_pulse passes center [s] instead of center / duration to gzr; check gz and area.
        assert_same_gradient(ours[1], theirs[1])
        assert float(ours[2].area) == pytest.approx(-0.5 * float(ours[1].area), rel=1e-3)
    else:
        for grad, expected in zip(ours[1:], theirs[1:], strict=False):  # pypulseq's arbitrary pulse has no rephaser
            assert_same_gradient(grad, expected)


def test_adc_arbitrary_and_extended_gradients() -> None:
    ours, theirs = ms.make_adc(64, duration=3.2e-3, system=OURS), pp.make_adc(64, duration=3.2e-3, system=THEIRS)
    assert float(ours.dwell) == pytest.approx(theirs.dwell) and float(ours.delay) == pytest.approx(theirs.delay)
    assert float(ours.end) == pytest.approx(pp.calc_duration(theirs))
    shape = 2e5 * np.sin(np.linspace(0, np.pi, 101))
    for oversampling in (False, True):
        assert_same_gradient(
            ms.make_arbitrary_grad('x', shape, oversampling=oversampling, system=OURS),
            pp.make_arbitrary_grad('x', shape, oversampling=oversampling, system=THEIRS),
        )
    times, amplitudes = [1e-4, 3e-4, 1e-3, 1.2e-3], [0, 2e5, 2e5, 0]
    assert_same_gradient(
        ms.make_extended_trapezoid('z', amplitudes, times, system=OURS),
        pp.make_extended_trapezoid('z', amplitudes, times=times, system=THEIRS),
    )
    sampled = pp.make_extended_trapezoid('z', amplitudes, times=times, convert_to_arbitrary=True, system=THEIRS)
    np.testing.assert_allclose(
        ms.make_extended_trapezoid('z', amplitudes, times, system=OURS).resample(OURS.grad_raster_time).numpy(),
        sampled.waveform,
    )


@pytest.mark.parametrize(
    ('area', 'start', 'end', 'duration'),
    [(100.0, 0.0, 0.0, None), (100.0, 2e5, -1e5, None), (-50.0, 1e5, 1e5, None), (200.0, 0.0, 3e5, 2e-3)],
)
def test_make_extended_trapezoid_area(area: float, start: float, end: float, duration: float | None) -> None:
    ours = ms.make_extended_trapezoid_area('x', area=area, first=start, last=end, system=OURS, duration=duration)
    theirs, tt, values = pp.make_extended_trapezoid_area(area, 'x', start, end, system=THEIRS, duration=duration)
    assert_same_gradient(ours, theirs)
    np.testing.assert_allclose(ours.sample_times.numpy(), tt, atol=1e-12)
    np.testing.assert_allclose(ours.waveform.numpy(), values)


def test_align_and_split() -> None:
    def make(module: object, system: object) -> tuple:
        blip = module.make_trapezoid('y', area=50.0, system=system)  # type: ignore[attr-defined]
        gx = module.make_trapezoid('x', area=1000.0, duration=2e-3, system=system)  # type: ignore[attr-defined]
        duration = float(blip.rise_time + blip.flat_time + blip.fall_time)
        up, down = module.split_gradient_at(blip, duration / 2, system=system)  # type: ignore[attr-defined]
        aligned = module.align(right=up, left=[down, gx])  # type: ignore[attr-defined]
        return (*aligned, *module.split_gradient(gx, system=system))  # type: ignore[attr-defined]

    for ours, theirs in zip(make(ms, OURS), make(pp, THEIRS), strict=True):
        assert_same_gradient(ours, theirs)
    centered = ms.align(center=ms.make_trapezoid('x', area=10.0, system=OURS), left=ms.make_delay(1e-3))[0]
    assert float(centered.delay) == pytest.approx((1e-3 - float(centered.duration)) / 2)


def test_split_gradient_at_keeps_the_waveform() -> None:
    grad = ms.make_trapezoid('x', area=300.0, duration=1e-3, delay=2e-4, system=OURS)
    first, second = ms.split_gradient_at(grad, 5e-4, system=OURS)
    both = first.sample(torch.tensor(TIMES)) + second.sample(torch.tensor(TIMES))
    both -= torch.where(
        torch.isclose(torch.tensor(TIMES), torch.tensor(5e-4, dtype=torch.float64)),
        first.sample(torch.tensor(5e-4, dtype=torch.float64)),
        0,
    )
    torch.testing.assert_close(both, grad.sample(torch.tensor(TIMES)))


def test_triggers_labels_and_rf_calculations() -> None:
    output = ms.make_trigger('osc0', duration=1e-3)
    assert output.kind == 'output' and ms.make_trigger('physio1').kind == 'input'
    label = ms.make_label('LIN', 2, 'INC')
    assert label.operation == 'INC'
    with pytest.raises(AttributeError):
        _ = label.type  # type: ignore[attr-defined]
    rf = ms.make_sinc_pulse(0.5, duration=2e-3, time_bw_product=4, system=OURS)
    theirs = pp.make_sinc_pulse(0.5, duration=2e-3, time_bw_product=4, system=THEIRS)
    assert ms.calc_rf_bandwidth(rf) == pytest.approx(pp.calc_rf_bandwidth(theirs), rel=0.02)
    assert float(rf.center) == pytest.approx(pp.calc_rf_center(theirs)[0])


def spin_echo(m: object, system: object, lines: int = 4) -> object:
    """Build the same spin-echo sequence with mr1.seq or pypulseq."""
    seq = m.Sequence(system=system)  # type: ignore[attr-defined]
    rf, gz, gzr = m.make_sinc_pulse(
        math.pi / 2, duration=2e-3, slice_thickness=5e-3, return_gz=True, system=system, use='excitation'
    )  # type: ignore[attr-defined]
    refocus = m.make_block_pulse(math.pi, duration=1e-3, delay=system.rf_dead_time, system=system, use='refocusing')  # type: ignore[attr-defined]
    gx = m.make_trapezoid('x', flat_area=64 / 0.2, flat_time=3.2e-3, system=system)  # type: ignore[attr-defined]
    adc = m.make_adc(64, duration=3.2e-3, delay=float(gx.rise_time), phase_offset=0.4, system=system)  # type: ignore[attr-defined]
    gx_pre = m.make_trapezoid('x', area=float(gx.area) / 2, duration=1e-3, system=system)  # type: ignore[attr-defined]
    for line in range(lines):
        gy = m.make_trapezoid('y', area=(line - lines / 2) / 0.2, duration=1e-3, system=system)  # type: ignore[attr-defined]
        seq.add_block(rf, gz)
        seq.add_block(gzr, gx_pre)
        seq.add_block(refocus)
        seq.add_block(gy)
        seq.add_block(gx, adc)
        seq.add_block(m.make_delay(5e-3))  # type: ignore[attr-defined]
    return seq


def test_rf_and_adc_times_and_kspace_match_pypulseq() -> None:
    ours, theirs = spin_echo(ms, OURS), spin_echo(pp, THEIRS)
    rf = ours.rf_times()
    t_exc, fp_exc, t_ref = rf.excitation, rf.excitation_offsets, rf.refocusing
    p_exc, p_fp_exc, p_ref, *_ = theirs.rf_times()
    np.testing.assert_allclose(t_exc.numpy(), p_exc, atol=1e-9)
    np.testing.assert_allclose(t_ref.numpy(), p_ref, atol=1e-9)
    np.testing.assert_allclose(fp_exc.numpy(), np.asarray(p_fp_exc).reshape(2, -1), atol=1e-6)
    adc = ours.adc_times()
    t_adc, offsets = adc.samples, adc.offsets
    p_t_adc, p_offsets = theirs.adc_times()
    np.testing.assert_allclose(t_adc.numpy(), p_t_adc, atol=1e-9)
    np.testing.assert_allclose(offsets[1].numpy(), np.asarray(p_offsets)[:, 1], atol=1e-9)
    kspace = ours.calculate_kspace()
    k_adc, *_ = theirs.calculate_kspace()
    np.testing.assert_allclose(kspace.k_adc.numpy(), k_adc, atol=1e-2)
    delayed, *_ = theirs.calculate_kspace(trajectory_delay=[2e-5, 0, 1e-5])
    np.testing.assert_allclose(ours.calculate_kspace((2e-5, 0, 1e-5)).k_adc.numpy(), delayed, atol=1e-2)
    # A constant background gradient adds offset * time since the excitation, mirrored at the refocusing.
    offset = ours.calculate_kspace(gradient_offset=(0.0, 30.0, 0.0)).k_adc[1] - kspace.k_adc[1]
    line = torch.searchsorted(t_exc, t_adc) - 1
    reference = t_ref[line]
    expected = 30.0 * (-(reference - t_exc[line]) + (t_adc - reference))
    torch.testing.assert_close(offset, expected)


def test_kspace_resets_at_the_excitation() -> None:
    seq = ms.Sequence()
    seq.add_block(ms.make_trapezoid('x', area=100.0, duration=1e-3))
    seq.add_block(ms.make_block_pulse(math.pi / 2, duration=1e-4, use='excitation'))
    seq.add_block(ms.make_trapezoid('x', area=50.0, duration=1e-3))
    seq.add_block(ms.make_adc(4, dwell=1e-5))
    kspace = seq.calculate_kspace()
    index = int(torch.argmin((kspace.t_k - kspace.t_excitation[0]).abs()))
    assert float(kspace.k[0, index]) == pytest.approx(0.0, abs=1e-9)


def test_check_timing() -> None:
    assert spin_echo(ms, OURS).check_timing() == []
    assert spin_echo(pp, THEIRS).check_timing()[0]
    seq = ms.Sequence(system=OURS)
    rf = ms.make_block_pulse(1.0, duration=1e-3, delay=OURS.rf_dead_time, system=OURS)
    rf.delay = 5e-5  # less than the dead time
    seq.add_block(rf)
    seq.add_block(ms.make_trapezoid('x', area=10.0, duration=1.0005e-3, system=ms.Opts(grad_raster_time=5e-6)))
    seq.add_block(ms.make_delay(1.234567e-3))
    errors = seq.check_timing()
    assert {(e.block, e.event, e.field) for e in errors} >= {
        (0, 'rf', 'delay'),
        (1, 'gx', 'flat_time'),
        (2, 'block', 'duration'),
    }
    assert 'RF dead time' in str(errors[0])


def test_time_fields_are_float64() -> None:
    """Times keep float64 precision, also when given as float32 tensors or converted to float32."""
    grad = ms.make_trapezoid('x', area=100.0, system=OURS)
    grad.delay = torch.tensor(0.12345, dtype=torch.float32)
    assert grad.delay.dtype == torch.float64 and grad.amplitude.dtype == torch.float64
    trigger_seq = ms.Sequence([ms.Block.from_events(ms.make_trigger('physio1', duration=1e-3))]).to(torch.float32)
    assert trigger_seq[0].triggers[0].duration.dtype == torch.float64
    rf = ms.make_arbitrary_rf(np.ones(20), 0.5, center=1.5e-5)
    assert rf.center.dtype == torch.float64 and float(rf.center) == pytest.approx(1.5e-5, abs=1e-15)


def test_split_gradient() -> None:
    grad = ms.make_trapezoid('x', amplitude=1e5, flat_time=1e-3, delay=0.12345, system=OURS)
    parts = ms.split_gradient(grad, system=OURS)
    assert float(parts[0].delay) == pytest.approx(0.12345, abs=1e-12)  # a long delay stays on the raster
    assert sum(float(p.area) for p in parts) == pytest.approx(float(grad.area))
    with pytest.raises(ValueError, match='triangle'):
        ms.split_gradient(ms.make_trapezoid('x', area=10.0, system=OURS))


def test_trapezoid_ramps() -> None:
    """An explicit rise time is kept when the fall time differs, and None means the system default."""
    grad = ms.make_trapezoid('x', area=500.0, flat_time=1e-3, rise_time=2e-4, fall_time=1e-4, system=OURS)
    assert (float(grad.rise_time), float(grad.fall_time)) == pytest.approx((2e-4, 1e-4))
    assert float(grad.area) == pytest.approx(500.0)


def test_opts_frozen() -> None:
    """System limits are not changed after creation."""
    with pytest.raises(AttributeError):
        OURS.max_grad = 1.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ('make', 'match'),
    [
        (lambda: ms.make_trapezoid('x', area=100.0, duration=1e-3, flat_time=5e-4, rise_time=1e-4), 'not both'),
        (lambda: ms.make_trapezoid('x', amplitude=1e5, duration=1e-3, flat_time=5e-4), 'not both'),
        (lambda: ms.make_trapezoid('x', flat_area=100.0, duration=1e-3, flat_time=5e-4), 'not both'),
        (lambda: ms.make_arbitrary_grad('x', [0.0, 1e4, 0.0], delay=-1e-5), 'delay'),
        (lambda: ms.make_adc(8, dwell=1e-5, delay=-1e-5), 'delay'),
        (lambda: ms.make_trigger('physio1', delay=-1e-5), 'delay'),
        (lambda: ms.make_sinc_pulse(math.pi / 2, duration=1e-3, delay=-1e-5), 'delay'),
        (lambda: ms.make_arbitrary_rf(torch.ones(10), math.pi / 2, delay=-1e-5), 'delay'),
        (lambda: ms.make_sinc_pulse(math.pi / 2, duration=0.4e-6), 'at least one sample'),
        (lambda: ms.make_gauss_pulse(math.pi / 2, duration=0.4e-6), 'at least one sample'),
        (lambda: ms.make_adiabatic_pulse('hypsec', duration=3e-6), 'at least 4 samples'),
        (lambda: ms.make_arbitrary_rf(torch.tensor([1.0, -1.0]), math.pi / 2), 'sum to zero'),
        (lambda: ms.make_adc(10, dwell=0.0), 'finite and positive'),
        (lambda: ms.make_adc(10, duration=-1e-3), 'finite and positive'),
        (lambda: ms.make_arbitrary_rf(torch.ones(2), math.pi / 2, dwell=0.0), 'finite and positive'),
        (lambda: ms.make_sinc_pulse(math.pi / 2, duration=0.0), 'finite and positive'),
        (lambda: ms.make_gauss_pulse(math.pi / 2, duration=0.0), 'finite and positive'),
        (lambda: ms.make_sinc_pulse(math.pi / 2, duration=1e-3, dwell=0.0), 'finite and positive'),
        (lambda: ms.make_block_pulse(math.pi / 2, bandwidth=0.0), 'positive'),
        (lambda: ms.make_adiabatic_pulse('hypsec', dwell=0.0), 'finite and positive'),
        (lambda: ms.make_extended_trapezoid_area('x', area=math.nan, first=0.0, last=0.0), 'finite'),
        (lambda: ms.make_extended_trapezoid_area('x', area=100.0, first=math.inf, last=0.0), 'finite'),
        (lambda: ms.make_extended_trapezoid_area('x', area=100.0, first=0.0, last=math.nan), 'finite'),
        (lambda: ms.make_extended_trapezoid_area('x', area=0.1, first=0.0, last=0.0, duration=10e-6), 'two gradient'),
        (lambda: ms.make_adc(8, system=OURS), 'either dwell or duration'),
        (lambda: ms.make_trapezoid('x', area=100.0, duration=3e-4, rise_time=2e-4), 'too short'),
        (lambda: ms.make_trapezoid('x', amplitude=1e5, duration=1e-4, rise_time=2e-4), 'too short'),
        (lambda: ms.make_trapezoid('x', amplitude=1e6, flat_time=1e-3, rise_time=0.0), 'infinite slew'),
        (lambda: ms.make_trapezoid('x', flat_area=0.0, flat_time=0.0), 'flat_time must be positive'),
        (lambda: ms.make_label('LIN', 1.9), 'integer'),
        (lambda: ms.make_block_pulse(math.pi / 2, duration=0.4e-6), 'half an RF raster'),
    ],
)
def test_makers_reject_invalid_arguments(make: Callable[[], object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make()


def test_maker_edge_cases() -> None:
    from tests.helper import SYSTEM

    # make_extended_trapezoid_area: infinite slew, and a differentiable area.
    assert float(ms.make_extended_trapezoid_area('x', area=100.0, first=0.0, last=0.0, system=SYSTEM).area) == (
        pytest.approx(100.0)
    )
    area = torch.tensor(100.0, dtype=torch.float64, requires_grad=True)
    grad = ms.make_extended_trapezoid_area('x', area=area, first=0.0, last=0.0, system=OURS)
    assert float(torch.autograd.grad(grad.area, area)[0]) == pytest.approx(1.0)
    # An off-raster block pulse keeps its flip angle.
    assert float(ms.make_block_pulse(math.pi / 2, duration=1.5e-6).flip_angle) == pytest.approx(math.pi / 2)
    # A slice-select gradient stays on the gradient raster when the RF dead time is not.
    system = ms.Opts(rf_dead_time=105e-6, grad_raster_time=10e-6)
    rf, gz, _ = ms.make_sinc_pulse(math.pi / 2, duration=2e-3, slice_thickness=5e-3, return_gz=True, system=system)
    assert ms.Sequence([ms.Block.from_events(rf, gz)], system=system).check_timing() == []
