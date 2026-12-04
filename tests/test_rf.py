"""Tests for RF pulse design and the exact pulse profile, `mr1.seq.rf`."""

import math
from typing import Any

import pytest
import torch

from mr1.seq import RF, Block, Opts, Sequence, make_adc, make_sinc_pulse, make_trapezoid
from mr1.seq.rf import (
    ab_to_rotation,
    firls,
    profile,
    rotation_to_ab,
    slice_select,
    slr,
    small_tip,
    small_tip_matrix,
)
from tests import bloch

SYSTEM = Opts(max_grad=math.inf, max_slew=math.inf, rf_dead_time=0, rf_ringdown_time=0, adc_dead_time=0)
"""No gradient limits, no dead times."""

OFFSET = torch.linspace(-4000, 4000, 401, dtype=torch.float64)
PASSBAND = OFFSET.abs() <= 500
STOPBAND = OFFSET.abs() >= 900


def sinc(flip_angle: float, **kwargs: Any) -> RF:
    """Make a 2 ms sinc pulse with a time-bandwidth product of 4."""
    rf = make_sinc_pulse(flip_angle, duration=2e-3, time_bw_product=4, **kwargs)
    assert isinstance(rf, RF)
    return rf


def passband_pulse(flip_angle: float, **kwargs: Any) -> RF:
    """Design a passband of `flip_angle` [rad] up to 500 Hz, stopband from 900 Hz, transition band free."""
    weight = (PASSBAND | STOPBAND).double()
    return small_tip(flip_angle * PASSBAND, OFFSET, 2.56e-3, weight=weight, dwell=1e-5, **kwargs)


def test_small_tip_design_holds_for_small_flip_angles() -> None:
    """At 5°, the exact profile matches the small-tip model and the target; the RF of a real, even target is real."""
    flip_angle = math.radians(5)
    rf = passband_pulse(flip_angle)
    result = profile(rf, offset=OFFSET)
    linear = small_tip_matrix(OFFSET, len(rf.signal), rf.dwell) @ (2 * math.pi * rf.dwell * rf.signal)
    assert float((result.rotation - linear).abs().max()) < 1e-3 * flip_angle
    assert float((result.flip_angle[PASSBAND] - flip_angle).abs().max()) < 0.15 * flip_angle
    assert float(result.flip_angle[STOPBAND].max()) < 0.1 * flip_angle
    assert float(result.phase[PASSBAND].abs().max()) < 0.05
    assert float(rf.signal.imag.abs().max()) < 1e-9 * float(rf.signal.abs().max())
    assert float(rf.center) == pytest.approx(1.28e-3)


def test_phase_and_frequency_offsets_rotate_and_shift_the_profile() -> None:
    """The RF phase offset rotates the profile axis; the frequency offset moves the passband to it."""
    flip_angle = math.radians(5)
    rf = passband_pulse(flip_angle, phase_offset=1.0, freq_offset=1500.0)
    result = profile(rf, offset=OFFSET + 1500.0)
    assert float((result.flip_angle[PASSBAND] - flip_angle).abs().max()) < 0.15 * flip_angle
    assert float((result.phase[PASSBAND] - 1.0).abs().max()) < 0.05


def test_profile_matches_isochromat_rotations() -> None:
    """Against a direct rotation of isochromats through the RF cells, with B1 and RF offsets."""
    rf = sinc(math.radians(70), phase_offset=0.3, freq_offset=200.0)
    offset = torch.linspace(-3000, 3000, 41, dtype=torch.float64)
    b1 = 0.9 * complex(math.cos(0.2), math.sin(0.2))
    result = profile(rf, offset=offset, b1=b1)

    dt = rf.dwell
    time = (torch.arange(len(rf.signal), dtype=torch.float64) + 0.5) * dt
    carrier = torch.exp(1j * (rf.phase_offset + 2 * math.pi * rf.freq_offset * time))
    # The mirror image of Pulseq's sense: right-handed rotations, spins precessing as exp(-2πi f t).
    rotation = (2 * math.pi * dt * b1 * rf.signal * carrier).conj()
    m = torch.zeros(len(offset), 3, dtype=torch.float64)
    m[:, 2] = 1
    for cell in rotation:
        omega = torch.stack((cell.real.expand_as(offset), cell.imag.expand_as(offset), -2 * math.pi * offset * dt), -1)
        m = bloch._rotate(m, omega)
    # Undo the precession from the center to the end, and mirror back to Pulseq's sense.
    duration = len(rf.signal) * dt
    mxy = (torch.complex(m[:, 0], m[:, 1]) * torch.exp(2j * math.pi * offset * (duration - rf.center))).conj()
    torch.testing.assert_close(result.mxy, mxy, rtol=0, atol=1e-10)
    torch.testing.assert_close(result.mz, m[:, 2], rtol=0, atol=1e-10)


@pytest.mark.parametrize('channel', ['x', 'y', 'z'])
def test_gradient_profile_is_the_offset_profile(channel: str) -> None:
    """A constant gradient during the pulse acts as the off-resonance G·r; the ramps around it do not count."""
    rf = sinc(math.radians(30), system=SYSTEM)
    gradient = make_trapezoid(channel, amplitude=1e5, flat_time=2e-3, rise_time=2e-4, system=SYSTEM)
    rf.delay = gradient.rise_time
    coordinate = torch.linspace(-0.02, 0.02, 21, dtype=torch.float64)
    position = torch.zeros(len(coordinate), 3, dtype=torch.float64)
    position[:, 'zyx'.index(channel)] = coordinate
    spatial = profile(rf, gradient, position=position, offset=50.0)
    spectral = profile(rf, offset=1e5 * coordinate + 50.0)
    torch.testing.assert_close(spatial.a, spectral.a)
    torch.testing.assert_close(spatial.b, spectral.b)


def test_profile_broadcasts_and_reports_refocusing() -> None:
    """Offsets and B1 broadcast; a 180° pulse on resonance refocuses with β² = -1 along x."""
    rf = sinc(math.pi)
    result = profile(rf, offset=torch.tensor([0.0, 100.0])[:, None], b1=torch.tensor([1.0, 0.5, 0.0]))
    assert result.a.shape == (2, 3)
    torch.testing.assert_close(result.refocusing[0, 0], torch.tensor(-1 + 0j, dtype=torch.complex128))
    torch.testing.assert_close(result.flip_angle[0], torch.tensor([math.pi, math.pi / 2, 0.0], dtype=torch.float64))


def test_design_gradients() -> None:
    """The design is differentiable with respect to target, offsets, weights and regularization."""
    offset = torch.tensor([-300.0, -100.0, 0.0, 150.0, 400.0], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([0.0, 0.05, 0.1, 0.05, 0.0], dtype=torch.float64, requires_grad=True)
    weight = torch.tensor([1.0, 0.5, 2.0, 1.0, 1.0], dtype=torch.float64, requires_grad=True)
    regularization = torch.tensor(1e-3, dtype=torch.float64, requires_grad=True)

    def samples(target: torch.Tensor, offset: torch.Tensor, weight: torch.Tensor, reg: torch.Tensor) -> torch.Tensor:
        rf = small_tip(target, offset, 4e-4, weight=weight, regularization=reg, dwell=1e-4)
        return torch.view_as_real(rf.signal)

    assert torch.autograd.gradcheck(samples, (target, offset, weight, regularization))


def test_regularization_does_not_depend_on_sampling() -> None:
    """The same regularization gives about the same pulse on a denser offset grid and a finer raster."""
    coarse = passband_pulse(math.radians(5))
    offset = torch.linspace(-4000, 4000, 1601, dtype=torch.float64)
    passband, stopband = offset.abs() <= 500, offset.abs() >= 900
    fine = small_tip(math.radians(5) * passband, offset, 2.56e-3, weight=(passband | stopband).double(), dwell=5e-6)
    coarse_profile, fine_profile = profile(coarse, offset=OFFSET), profile(fine, offset=OFFSET)
    assert float((coarse_profile.rotation - fine_profile.rotation).abs().max()) < 0.02 * math.radians(5)


def test_ppm_offsets_and_dead_time() -> None:
    """Ppm offsets shift the passband and rotate the profile; the delay defaults to the RF dead time."""
    system = Opts(rf_dead_time=1e-4, b0=3.0)
    flip_angle = math.radians(5)
    rf = passband_pulse(flip_angle, freq_ppm=10.0, phase_ppm=0.5 / (1e-6 * system.larmor_frequency), system=system)
    assert float(rf.delay) == pytest.approx(1e-4)
    result = profile(rf, offset=OFFSET + 1e-5 * system.larmor_frequency, larmor_frequency=system.larmor_frequency)
    assert float((result.flip_angle[PASSBAND] - flip_angle).abs().max()) < 0.15 * flip_angle
    assert float((result.phase[PASSBAND] - 0.5).abs().max()) < 0.05


def test_asymmetric_center() -> None:
    """With the center at the end, the profile phase is referenced there: no rephasing after the pulse."""
    flip_angle = math.radians(5)
    rf = passband_pulse(flip_angle, center=2.56e-3)
    result = profile(rf, offset=OFFSET)
    assert float(rf.center) == pytest.approx(2.56e-3)
    linear = small_tip_matrix(OFFSET, len(rf.signal), rf.dwell, center=2.56e-3)
    linear = linear @ (2 * math.pi * rf.dwell * rf.signal)
    # The error of the approximation (of third order in θ) is larger for a pulse that ends at its peak.
    assert float((result.rotation - linear).abs().max()) < 0.03 * flip_angle
    assert float((result.rotation[PASSBAND] - flip_angle).abs().mean()) < 0.3 * flip_angle


def test_profile_apply_and_rotation_gradient() -> None:
    """`apply` from equilibrium is (mxy, mz); `rotation` has finite gradients where nothing is excited."""
    result = profile(sinc(math.radians(60)), offset=torch.linspace(-5000, 5000, 11, dtype=torch.float64))
    mxy, mz = result.apply(torch.zeros_like(result.mxy), torch.ones_like(result.mz))
    torch.testing.assert_close(mxy, result.mxy)
    torch.testing.assert_close(mz, result.mz)
    b = torch.zeros((), dtype=torch.complex128, requires_grad=True)
    a = torch.ones((), dtype=torch.complex128)
    (grad,) = torch.autograd.grad(type(result)(a, b).rotation.real, b)
    assert bool(torch.isfinite(torch.view_as_real(grad)).all())


def test_design_and_profile_validation() -> None:
    with pytest.raises(ValueError, match='multiple'):
        small_tip(torch.zeros(3), torch.zeros(3), 1.5e-5, dwell=1e-5)
    with pytest.raises(ValueError, match='same number'):
        small_tip(torch.zeros(3), torch.zeros(4), 1e-3)
    with pytest.raises(ValueError, match='non-negative'):
        small_tip(torch.zeros(3), torch.zeros(3), 1e-3, weight=-torch.ones(3))
    with pytest.raises(ValueError, match='no RF'):
        profile(make_trapezoid('z', area=1.0))
    with pytest.raises(ValueError, match='either one block'):
        profile(Block(rf=sinc(0.1)), make_trapezoid('z', area=1.0))
    with pytest.raises(ValueError, match=r'\(z, y, x\)'):
        profile(sinc(0.1), position=torch.zeros(4))


def test_slr_transforms_invert_each_other() -> None:
    """The inverse SLR transform recovers the rotations, and the polynomials give the exact profile."""
    rotation = torch.polar(torch.rand(64, dtype=torch.float64), 6 * torch.rand(64, dtype=torch.float64))
    a, b = rotation_to_ab(rotation)
    torch.testing.assert_close(ab_to_rotation(a, b), rotation)
    # On a fine raster, the hard-pulse model of SLR is the simulated pulse: compare Mz, independent of the reference.
    rf = slr(math.radians(120), 1e-3, time_bw_product=6, filter_type='min', dwell=1e-6)
    offset = torch.linspace(-15000, 15000, 61, dtype=torch.float64)
    a, b = rotation_to_ab(2 * math.pi * rf.dwell * rf.signal)
    z = torch.exp(2j * math.pi * offset[:, None] * rf.dwell * torch.arange(len(a) + 1, dtype=torch.float64))
    mz = (z[:, :-1] @ a).abs() ** 2 - (z[:, 1:] @ b).abs() ** 2
    torch.testing.assert_close(profile(rf, offset=offset).mz, mz, rtol=0, atol=1e-4)


def test_firls_matches_scipy() -> None:
    signal = pytest.importorskip('scipy.signal')
    for n in (31, 61):
        expected = signal.firls(n, [0, 0.2, 0.3, 1.0], [1, 1, 0, 0], weight=[1, 10])
        taps = firls(n, [(0.0, 0.1), (0.15, 0.5)], [1.0, 0.0], [1.0, 10.0])
        torch.testing.assert_close(taps, torch.as_tensor(expected), rtol=0, atol=1e-10)


OFFSET_SLR = torch.linspace(-12000, 12000, 961, dtype=torch.float64)


@pytest.mark.parametrize('filter_type', ['ls', 'ms', 'min', 'max'])
@pytest.mark.parametrize(
    ('use', 'flip_angle'), [('excitation', 90), ('excitation', 30), ('refocusing', 180), ('inversion', 180)]
)
def test_slr_profiles(use: str, flip_angle: float, filter_type: str) -> None:
    """The exact profile of SLR pulses: flip angle in the passband, nothing in the stopband."""
    duration, time_bw_product = 2e-3, 8
    rf = slr(
        math.radians(flip_angle),
        duration,
        time_bw_product=time_bw_product,
        use=use,
        filter_type=filter_type,
        dwell=1e-5,
    )
    edge = time_bw_product / duration / 2
    passband, stopband = OFFSET_SLR.abs() < 0.7 * edge, OFFSET_SLR.abs() > 1.4 * edge
    result = profile(rf, offset=OFFSET_SLR)
    sinc = filter_type == 'ms'  # a windowed sinc meets no ripple specification
    if use == 'refocusing':  # the spin-echo coefficient; its phase is linear only for linear-phase pulses
        assert float((result.refocusing[passband].abs() - 1).abs().max()) < (0.07 if sinc else 0.015)
        if filter_type in ('ls', 'ms'):
            assert float((result.refocusing[passband] + 1).abs().max()) < (0.11 if sinc else 0.015)
        assert float(result.refocusing[stopband].abs().max()) < 0.01
    elif use == 'inversion':
        assert float(result.mz[passband].max()) < (-0.85 if sinc else -0.98)
        assert float(result.mz[stopband].min()) > 0.99
    else:
        assert float((result.flip_angle[passband] / math.radians(flip_angle) - 1).abs().max()) < 0.045
        assert float(result.flip_angle[stopband].max()) < math.radians(2.5)
    assert rf.use == use
    lower, upper = {'min': (0.75, 1.0), 'max': (0.0, 0.25)}.get(filter_type, (0.5, 0.5))
    assert lower * duration <= float(rf.center) <= upper * duration  # minimum phase ends at its peak
    if filter_type in ('ls', 'ms'):
        assert float(rf.signal.imag.abs().max()) < 1e-12 * float(rf.signal.abs().max())


@pytest.mark.parametrize('filter_type', ['ls', 'min'])
def test_slice_select_refocuses_to_the_pulse_center(filter_type: str) -> None:
    """After the rephaser, the isochromat simulation of the slice is the center-referenced profile."""
    rf = slr(math.radians(60), 2e-3, time_bw_product=6, filter_type=filter_type, system=SYSTEM)
    pulse = slice_select(rf, 5e-3, time_bw_product=6, channel='y', system=SYSTEM)
    assert pulse.gradient.channel == pulse.rephaser.channel == 'y'
    assert float(rf.delay) == 0 < float(pulse.rf.delay)  # the input is not changed
    rf_delayed, gradient, rephaser = pulse
    seq = Sequence(
        [Block.from_events(rf_delayed, gradient), Block.from_events(rephaser), Block(adc=make_adc(1, dwell=2e-6))]
    )
    y = torch.linspace(-8e-3, 8e-3, 33, dtype=torch.float64)
    position = torch.stack((0 * y, y, 0 * y), -1)
    zeros = torch.zeros_like(y)
    signal = bloch.simulate(seq, position, zeros, zeros + 1, math.inf, math.inf)[0]
    reference = (signal * -1j).conj()  # receiver phase π/2; the simulation is the conjugate of Pulseq's sense
    result = profile(rf_delayed, gradient, position=position)
    torch.testing.assert_close(result.mxy, reference, rtol=0, atol=1e-6)
    inside = y.abs() < 1.5e-3
    assert float((result.flip_angle[inside] - math.radians(60)).abs().max()) < math.radians(3)
    assert float(result.phase[inside].abs().max()) < 0.15  # minimum phase: about linear, around the isodelay


def test_slr_flip_angle_gradient() -> None:
    """The SLR pulse is differentiable with respect to its flip angle."""

    def samples(flip_angle: torch.Tensor) -> torch.Tensor:
        return torch.view_as_real(slr(flip_angle, 4e-4, time_bw_product=4, dwell=2e-5).signal)

    assert torch.autograd.gradcheck(samples, (torch.tensor(1.2, dtype=torch.float64, requires_grad=True),))


def test_slr_minimum_phase_with_frequency_offset() -> None:
    """The isodelay, and so the center, does not depend on the frequency offset of the pulse."""
    on_resonance = slr(math.radians(90), 2e-3, time_bw_product=6, filter_type='min', system=SYSTEM)
    shifted = slr(math.radians(90), 2e-3, time_bw_product=6, filter_type='min', freq_offset=3000.0, system=SYSTEM)
    assert float(shifted.center) == pytest.approx(float(on_resonance.center), abs=1e-9)
    result = profile(shifted, offset=OFFSET_SLR + 3000)
    inside = OFFSET_SLR.abs() < 1000
    assert float((result.flip_angle[inside] - math.pi / 2).abs().max()) < 0.03
    assert float(result.phase[inside].abs().max()) < 0.15
