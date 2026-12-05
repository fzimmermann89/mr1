"""Spectral-spatial pulses: slice-selective sub-pulses on an oscillating gradient, weighted by a spectral filter.

After the Spectral-Spatial RF Pulse Design toolbox of A. B. Kerr and P. E. Z. Larson
(https://github.com/LarsonLab/Spectral-Spatial-RF-Pulse-Design, BSD-3-Clause), in torch and SI units,
without its SLR (large-tip) variant and its B1-minimizing VERSE.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from mr1.seq.events import RF, ArbitraryGradient, Scalar, interp
from mr1.seq.make import make_arbitrary_grad
from mr1.seq.pulses import _dwell
from mr1.seq.rf._common import designed_rf, recenter
from mr1.seq.rf._profile import profile
from mr1.seq.rf._slr import isodelay, slr_filter
from mr1.seq.rf._spectral import Band, SpectralFilter, alias_bands, spectral_correction, spectral_filter
from mr1.seq.rf._verse import verse
from mr1.seq.system import Opts

_TIME_ORDER: dict[str, SpectralFilter] = {'min': 'max', 'max': 'min', 'linear': 'linear'}
"""The filter of `spectral_filter` whose taps, in time order, give each kind of spectral-spatial pulse."""

Trajectory = Literal['flyback', 'echo-planar']
"""Slice gradient of a spectral-spatial pulse: sub-pulses on the positive lobes only, or on all lobes."""


@dataclass
class SpectralSpatialPulse:
    """A spectral-spatial pulse: the RF and the slice gradient it plays on, with the rewinder.

    Unpacks as ``rf, gradient``.
    """

    rf: RF
    """The pulse; its center is the isodelay of the band with the largest flip angle."""

    gradient: ArbitraryGradient
    """The slice gradient on the gradient raster, with the same delay as the RF; it ends with the rewinder."""

    taps: torch.Tensor
    """Spectral filter, one tap per sub-pulse in time order: the response ``Σ_k taps_k exp(-2πi f k / fs)``
    is the flip angle at the frequency ``f``, relative to the largest flip angle."""

    sampling_frequency: float
    """Sub-pulses per second [Hz]: the spectral response repeats with it."""

    lobe_area: float
    """Area of one positive lobe of the slice gradient, with its ramps [1/m]."""

    rewinder_area: float
    """Area of the rewinder [1/m]."""

    def __iter__(self) -> Iterator[RF | ArbitraryGradient]:
        """Iterate over the RF and the gradient."""
        return iter((self.rf, self.gradient))


def _ramps(nb: int, nc: int, na: int, step: float) -> tuple[list[float], list[float], list[float]]:
    """Get the ramp up without RF, the part with RF and the ramp down without RF of a lobe.

    The samples are the values at the ends of the dwell times of a trapezoid that rises in `nb` dwell
    times, stays flat for ``na + 1`` and falls in `nb`, with the slope `step` per dwell time; RF plays on
    `nc` samples of each ramp.
    """
    up = [k * step for k in range(1, nb - nc + 1)]
    played = [k * step for k in range(nb - nc + 1, nb + 1)] + [nb * step] * na
    played += [k * step for k in range(nb, nb - nc, -1)]
    down = [k * step for k in range(nb - nc, -1, -1)]
    return up, played, down


def _shortest_trapezoid(area: float, max_grad: float, max_slew: float, dwell: float) -> list[float]:
    """Get the samples of the shortest trapezoid or triangle with an area [1/m] (``grad_mintrap``)."""
    sign, area = math.copysign(1.0, area), abs(area)
    step = max_slew * dwell
    nb = max(1, math.ceil(math.sqrt(area / step / dwell)))
    amplitude = area / (nb * dwell)
    na = 0
    if amplitude > max_grad:
        nb = math.ceil(max_grad / step)
        na = math.ceil((area - nb**2 * (max_grad / nb) * dwell) / max_grad / dwell)
        amplitude = area / (nb * nb + na * nb) / dwell * nb
    slope = amplitude / nb
    samples = [k * slope for k in range(1, nb + 1)] + [amplitude] * na + [k * slope for k in range(nb - 1, -1, -1)]
    return [sign * value for value in samples]


def _lobes(
    area: float, n: int | None, fraction: float, max_grad: float, max_slew: float, dwell: float, equal: bool
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Get one period of the slice gradient (``grad_ss`` and ``grad_min_bridge`` of the toolbox).

    Parameters
    ----------
    area
        Area of the part of a lobe that RF plays on [1/m].
    n
        Samples of a positive and a negative lobe together; None: the shortest lobes.
    fraction
        Fraction of the ramps that RF plays on.
    max_grad, max_slew
        Limits [Hz/m, Hz/m/s].
    dwell
        Sample spacing [s].
    equal
        The negative lobe is the positive one inverted (echo-planar); otherwise the shortest
        trapezoid of the same area (flyback).

    Returns
    -------
        The ramp up without RF, the part with RF and the ramp down without RF of the positive lobe, and
        the negative lobe [Hz/m]. With `n`, the positive lobe has the lowest amplitude for which the period
        still fits, and the rest of the period is flat top.
    """
    step = max_slew * dwell

    def played(nb: int) -> int:
        return max(1, math.ceil(nb * fraction))

    def ramp_area(nb: int) -> int:  # area of the played ramps, in slope steps times samples
        return (2 * nb - played(nb) + 1) * played(nb)

    if fraction > 0:  # the shortest lobe, a triangle if the amplitude allows
        a, b = (2 - fraction) * fraction, fraction
        nb = math.ceil((-b + math.sqrt(b * b + 4 * a * area / (step * dwell))) / (2 * a))
    else:
        nb = math.ceil(area / (2 * dwell) / step)
    na = 0
    slope = area / (ramp_area(nb) * dwell)
    if not (nb * slope <= max_grad * (1 + 1e-12) and slope <= step * (1 + 1e-12)):
        nb = math.ceil(max_grad / step)
        na = max(0, math.ceil((area - ramp_area(nb) * (max_grad / nb) * dwell) / dwell / max_grad))
        slope = area / ((ramp_area(nb) + nb * na) * dwell)
        if nb * slope > max_grad * (1 + 1e-9) or slope > step * (1 + 1e-9):
            raise ValueError('The slice gradient exceeds the gradient limits')

    def negative(lobe: list[float]) -> list[float]:
        return (
            [-value for value in lobe] if equal else _shortest_trapezoid(-sum(lobe) * dwell, max_grad, max_slew, dwell)
        )

    pieces = _ramps(nb, played(nb), na, slope)
    flyback = negative([*pieces[0], *pieces[1], *pieces[2]])
    if n is None:
        return (*pieces, flyback)
    if sum(map(len, pieces)) + len(flyback) > n:
        raise ValueError('The lobes of the slice gradient do not fit into the period: lower the sampling frequency')
    while nb > 1:  # lower the amplitude while a lobe with a longer flat top still fits
        fewer = nb - 1
        na = max(0, math.ceil((area - ramp_area(fewer) * step * dwell) / (fewer * step * dwell)))
        slope = area / ((ramp_area(fewer) + fewer * na) * dwell)
        if fewer * slope > max_grad or slope > step:
            break
        candidate = _ramps(fewer, played(fewer), na, slope)
        candidate_flyback = negative([*candidate[0], *candidate[1], *candidate[2]])
        if sum(map(len, candidate)) + len(candidate_flyback) >= n:
            break
        nb, flyback = fewer, candidate_flyback
    na = (n - 2 * (2 * nb + 1)) // 2 if equal else n - len(flyback) - (2 * nb + 1)
    slope = area / ((ramp_area(nb) + nb * na) * dwell)
    if nb * slope >= 1.001 * max_grad or slope > 1.001 * step:
        raise ValueError('The slice gradient exceeds the gradient limits')
    pieces = _ramps(nb, played(nb), na, slope)
    if abs(sum(pieces[1]) * dwell - area) > 1e-9 * area:
        raise RuntimeError('The played area of the slice gradient is wrong')  # an internal error
    lobe = [*pieces[0], *pieces[1], *pieces[2]]
    if equal:
        return (*pieces, [-value for value in lobe])
    ratio = -sum(flyback) / sum(lobe)
    return (*pieces, [value / ratio for value in flyback])


def _phase_slope(phase: torch.Tensor, position: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Fit the slope [rad/m] of a phase along positions, unwrapped, with weights."""
    step = phase.diff()
    unwrapped = torch.cat(
        (phase[:1], phase[0] + torch.cumsum(step - 2 * math.pi * torch.round(step / (2 * math.pi)), 0))
    )
    centered = position - (weight * position).sum() / weight.sum()
    return (weight * centered * unwrapped).sum() / (weight * centered**2).sum()


def spsp(
    bands: Sequence[Band],
    slice_thickness: float,
    *,
    time_bw_product: float = 4.0,
    trajectory: Trajectory = 'flyback',
    taps: torch.Tensor | Sequence[complex] | None = None,
    filter_type: SpectralFilter = 'min',
    num_taps: int | None = None,
    sampling_frequency: float | None = None,
    max_duration: float = 20e-3,
    verse_fraction: float = 0.8,
    slice_ripples: tuple[float, float] = (0.01, 0.01),
    correct_spectrum: bool = True,
    rewinder_area: float | None = None,
    channel: str = 'z',
    dwell: float | None = None,
    delay: float | None = None,
    freq_offset: Scalar = 0.0,
    phase_offset: Scalar = 0.0,
    freq_ppm: Scalar = 0.0,
    phase_ppm: Scalar = 0.0,
    max_grad: float | None = None,
    max_slew: float | None = None,
    system: Opts | None = None,
) -> SpectralSpatialPulse:
    """Design a spectral-spatial excitation: a flip angle per frequency band, in a slice.

    A train of small-tip slice-selective sub-pulses plays on the lobes of an oscillating slice gradient,
    one per lobe (Meyer et al., MRM 15:287, 1990). The sub-pulses select the slice; their weights, the
    taps of a spectral filter, select the frequency, with a response that repeats with the sampling
    frequency, the number of sub-pulses per second. As the Spectral-Spatial RF Pulse Design toolbox of
    Kerr and Larson (``ss_design``, small tip):

    - The slice gradient has the shortest positive lobe for the time-bandwidth product and slice, with
      the lowest amplitude that fits into the period. ``'flyback'``: the RF plays on the positive lobes,
      a triangle or trapezoid of opposite area flies back; ``'echo-planar'``: lobes of alternating sign,
      the RF plays on all, time-reversed on the negative ones.
    - Without a sampling frequency, the highest is taken at which the bands, folded into one period, do
      not overlap with different flip angles, and the filter meets them within `max_duration`.
    - The sub-pulse is a least-squares filter, VERSE-d onto the ramps (`verse`); without the spectral
      correction, in the frame of the band with the largest flip angle.
    - The spectral correction (`spectral_correction`) gives each sample its own taps, so the spectral
      response holds although the samples of a sub-pulse do not play at its center.
    - The rewinder refocuses the band with the largest flip angle across the slice, from the phase of the
      exact profile (`profile`), or has the given area.

    The design samples the gradient at the end of each dwell time, as the toolbox; the RF then plays the
    mean of two neighboring design samples, half a dwell time later, one sample more, so that it lines up
    with the continuous gradient.

    Parameters
    ----------
    bands
        Frequency bands [Hz] relative to the RF frequency, with the flip angle [rad] as amplitude and its
        largest deviation [rad] as ripple; stop bands have the amplitude 0.
    slice_thickness
        Slice thickness [m].
    time_bw_product
        Time-bandwidth product of the sub-pulses.
    trajectory
        ``'flyback'`` or ``'echo-planar'``.
    taps
        Taps of the spectral filter, one per sub-pulse, in time order, with the response 1 at the largest
        flip angle; None: designed from the bands. Taps of ``spectral_filter(..., filter_type='max')`` in
        time order make a ``'min'`` pulse here.
    filter_type
        ``'min'``: the largest sub-pulses at the end, so the excitation refocuses late, close to the end of
        the pulse (the toolbox's minimum phase); ``'max'``: its reverse; ``'linear'``: symmetric.
    num_taps
        Number of sub-pulses; None: the fewest that meet the bands.
    sampling_frequency
        Sub-pulses per second [Hz]; None: the highest feasible.
    max_duration
        Longest pulse [s], limits the number of designed sub-pulses (also with `num_taps`).
    verse_fraction
        Fraction of the gradient ramps that the RF plays on.
    slice_ripples
        Pass- and stop-band ripple of the sub-pulse filter (the toolbox's ``dzls``; relative ripples of the
        slice profile in the small-tip approximation).
    correct_spectrum
        Apply the spectral correction.
    rewinder_area
        Area of the rewinder [1/m]; None: from the exact profile.
    channel
        Gradient channel.
    dwell
        Sample spacing of the design and of the RF [s]; None: the RF raster.
    delay
        Delay of the RF and the gradient after the start of the block [s]; None: the RF dead time.
    freq_offset, phase_offset, freq_ppm, phase_ppm
        Frequency [Hz] and phase [rad] offsets of the RF, and their parts relative to the Larmor
        frequency [ppm].
    max_grad, max_slew
        Limits of the slice gradient [Hz/m, Hz/m/s]; None: those of `system`.
    system
        System limits; None: the defaults.

    Returns
    -------
        The pulse.
    """
    system = system or Opts()
    dwell = _dwell(dwell, system)
    max_grad = system.max_grad if max_grad is None else max_grad
    max_slew = system.max_slew if max_slew is None else max_slew
    if filter_type not in _TIME_ORDER:
        raise ValueError(f"Unknown spectral filter {filter_type!r}; use 'min', 'max' or 'linear'")
    if trajectory not in ('flyback', 'echo-planar'):
        raise ValueError(f"Unknown trajectory {trajectory!r}; use 'flyback' or 'echo-planar'")
    if not bands or max(band.amplitude for band in bands) <= 0:
        raise ValueError('Give at least one band with a positive flip angle')
    if not (slice_thickness > 0 and time_bw_product > 0 and max_duration > 0):
        raise ValueError('The slice thickness, time-bandwidth product and maximum duration must be positive')
    if not (0 < max_grad < math.inf and 0 < max_slew < math.inf):
        raise ValueError('A spectral-spatial pulse needs finite gradient limits')
    if sampling_frequency is not None and not sampling_frequency > 0:
        raise ValueError('The sampling frequency must be positive')
    if num_taps is not None and num_taps < 1:
        raise ValueError('A spectral filter needs at least one tap')
    if taps is not None:
        taps = torch.as_tensor(taps, dtype=torch.complex128)
        if taps.ndim != 1 or len(taps) == 0 or not bool((taps != 0).any()):
            raise ValueError('Give the taps as a non-empty, nonzero one-dimensional sequence')
    if not 0 <= verse_fraction <= 1:
        raise ValueError('The VERSE fraction must lie in [0, 1]')
    echo = trajectory == 'echo-planar'
    flip_angle = max(band.amplitude for band in bands)
    relative = [Band(b.low, b.high, b.amplitude / flip_angle, b.ripple / flip_angle) for b in bands]
    main = max(bands, key=lambda band: band.amplitude)
    frequency = (main.low + main.high) / 2
    area = time_bw_product / slice_thickness

    def feasible(samples: int) -> bool:  # samples per sub-pulse
        fs = 1 / (samples * dwell)
        # On an echo-planar gradient, positive and negative lobes differ off the slice center, which
        # replicates the response at half the sampling frequency.
        return alias_bands(relative, fs) is not None and (not echo or alias_bands(relative, fs / 2) is not None)

    up, played, down, back = _lobes(area, None, verse_fraction, max_grad, max_slew, dwell, echo)
    shortest = len(up) + len(played) + len(down) + (0 if echo else len(back))  # samples per sub-pulse
    if sampling_frequency is not None:
        candidates = [round(1 / (sampling_frequency * dwell))]
        if candidates[0] < shortest:
            raise ValueError(f'The sampling frequency is above the highest possible, {1 / (shortest * dwell):.1f} Hz')
        if taps is None and not feasible(candidates[0]):
            raise ValueError('The bands overlap when folded at this sampling frequency')
    else:
        widths = sorted((band.high - band.low for band in bands), reverse=True)
        longest = math.ceil(1 / (sum(widths[:2]) / 2 * dwell)) if len(widths) > 1 else 10 * shortest
        longest = min(longest, math.floor(max_duration / dwell))  # at least one period within the duration
        if longest < shortest:
            raise ValueError('The maximum duration is shorter than one period of the slice gradient')
        ok = [feasible(samples) for samples in range(shortest, longest + 1)] + [False]
        # Up to 10 sampling frequencies of each range of feasible ones, from the highest (as ss_design).
        candidates = []
        start = None
        for i, good in enumerate(ok):
            if good and start is None:
                start = i
            elif not good and start is not None:
                candidates += [shortest + j for j in range(start, i, math.ceil((i - start) / 10))]
                start = None
        if not candidates:
            raise ValueError('The bands overlap when folded at every possible sampling frequency')

    for samples in candidates:
        fs = 1 / (samples * dwell)
        up, played, down, back = _lobes(
            area, 2 * samples if echo else samples, verse_fraction, max_grad, max_slew, dwell, echo
        )
        if taps is not None:
            spectral = taps
            break
        lobe_time = (len(up) + len(played) + len(down)) * dwell
        most = (
            math.floor(max_duration / lobe_time)
            if echo
            else math.floor((max_duration - lobe_time) / (samples * dwell)) + 1
        )
        if most < 1 or (num_taps is not None and num_taps > most):
            continue
        folded = alias_bands(relative, fs)
        assert folded is not None
        try:
            spectral = spectral_filter(folded, num_taps, filter_type=_TIME_ORDER[filter_type], max_taps=max(most, 1))
        except ValueError:
            continue
        break
    else:
        raise ValueError('No spectral filter meets the bands within the maximum duration: widen the bands or ripples')

    # The sub-pulse, VERSE-d onto the ramps in the frame of the main band, and its spectral weights.
    n = len(played)
    gradient_played = torch.tensor(played, dtype=torch.float64)
    sub = slr_filter(n, time_bw_product, 'ls', *slice_ripples).real
    # Without the spectral correction, the sub-pulse is VERSE-d as the main band sees it; the correction
    # already removes the precession within the sub-pulses at every band.
    shift = 0.0 if echo or correct_spectrum else frequency * dwell
    mod = torch.polar(torch.ones(n, dtype=torch.float64), -2 * math.pi * shift * torch.arange(n, dtype=torch.float64))
    shape = verse(sub * mod, gradient_played) * mod.conj() if verse_fraction > 0 else sub.to(torch.complex128)
    period = len(up) + n + len(down) + (0 if echo else len(back))
    first = -(n - 1) / 2 if echo else -(n // 2)
    offsets = (first + torch.arange(n, dtype=torch.float64)) / period
    if correct_spectrum:
        in_periods = [Band(b.low / fs, b.high / fs, b.amplitude, b.ripple) for b in relative]
        weights = spectral_correction(spectral, offsets, in_periods, alternate=echo)
    else:
        weights = spectral[None, :].expand(n, -1)
    weights = flip_angle * weights

    def zeros(count: int) -> torch.Tensor:
        return torch.zeros(count, dtype=torch.complex128)

    rotation, gradient = [], []
    lobe = torch.tensor([*up, *played, *down], dtype=torch.float64)
    for k in range(len(spectral)):
        negative = echo and k % 2 == 1
        samples_k = weights[:, k].flip(0) * shape.flip(0) if negative else weights[:, k] * shape
        rotation += [zeros(len(up)), samples_k, zeros(len(down))]
        gradient.append(-lobe if negative else lobe)
        if not echo and k < len(spectral) - 1:
            rotation.append(zeros(len(back)))
            gradient.append(torch.tensor(back, dtype=torch.float64))
    design = torch.cat(rotation)
    waveform = torch.cat(gradient)
    # The RF half a dwell time later: the mean of neighboring samples, which then line up with the gradient.
    padded = torch.cat((zeros(1), design, zeros(1)))
    rf = designed_rf(
        (padded[1:] + padded[:-1]) / 2,
        dwell,
        len(padded[1:]) * dwell / 2,
        delay=delay,
        freq_offset=freq_offset,
        phase_offset=phase_offset,
        freq_ppm=freq_ppm,
        phase_ppm=phase_ppm,
        system=system,
        use='excitation',
    )
    recenter(rf, isodelay(rf, main.high - main.low, frequency))

    def event(samples: torch.Tensor, raster: float) -> ArbitraryGradient:
        """Make the gradient whose design sample k is its value at the end of dwell time k, on a raster."""
        times = torch.arange(len(samples) + 1, dtype=torch.float64) * dwell
        values = torch.cat((samples.new_zeros(1), samples))
        steps = math.ceil(float(times[-1]) / raster - 1e-9)
        centers = (torch.arange(steps, dtype=torch.float64) + 0.5) * raster
        return make_arbitrary_grad(
            channel,
            interp(centers, times, values),
            first=0.0,
            last=float(interp(torch.tensor([steps * raster], dtype=torch.float64), times, values)[0]),
            delay=rf.delay,
            dwell=raster,
            max_grad=max_grad * (1 + 1e-9),
            max_slew=max_slew * (1 + 1e-6),
            system=system,
        )

    if rewinder_area is None:
        zero = torch.zeros((), dtype=torch.float64)
        at_end = rf.replace(
            center=rf.duration, delay=zero, freq_offset=zero, phase_offset=zero, freq_ppm=zero, phase_ppm=zero
        )
        lobes = event(waveform, dwell)
        lobes.delay = zero
        z = torch.linspace(-slice_thickness / 2, slice_thickness / 2, 101, dtype=torch.float64)
        position = torch.zeros(len(z), 3, dtype=torch.float64)
        position[:, 'zyx'.index(channel)] = z
        result = profile(at_end, lobes, position=position, offset=frequency)
        # Spins precess as exp(+2πi k·r): the rewinder adds 2π area z to the phase at the end of the pulse.
        rewinder_area = float(-_phase_slope(result.phase, z, result.flip_angle.detach()) / (2 * math.pi))
    rewinder = torch.tensor(_shortest_trapezoid(rewinder_area, max_grad, max_slew, dwell), dtype=torch.float64)
    return SpectralSpatialPulse(
        rf=rf,
        gradient=event(
            torch.cat((waveform, rewinder)), dwell if system.grad_raster_time is None else system.grad_raster_time
        ),
        taps=spectral,
        sampling_frequency=fs,
        lobe_area=float(lobe.sum()) * dwell,
        rewinder_area=float(rewinder.sum()) * dwell,
    )
