"""Shinnar-Le Roux (SLR) pulse design, after Pauly et al., IEEE TMI 10:53 (1991), and sigpy's ``dzrf``.

A pulse of ``n`` hard pulses, each followed by the free precession of one sample, has the
Cayley-Klein parameters ``a = z^{n/2} A(z)``, ``b = z^{n/2} B(z)`` at its end, with ``z = exp(-2πi f dt)``
and polynomials in ``1/z``: ``A`` of degree ``n - 1``, ``B`` of degree ``n`` with no constant term.
Here ``A[k]`` and ``B[k]`` are the coefficients of ``z^{-k}``; ``B[0] = 0`` is dropped, so ``b[k]``
holds the coefficient of ``z^{-(k+1)}``. In Pulseq's sense of rotation (spins precessing as
``exp(+2πi f t)``, see `mr1.seq.rf`), sample ``j`` of complex rotation ``θ exp(iφ) = 2π dt s_j`` is the
spinor ``[[C, -S*], [S, C]]`` with ``C = cos(θ/2)`` and ``S = i exp(iφ) sin(θ/2)``, and::

    A_j = C A_{j-1} - S* B_{j-1},    B_j = z^{-1} (S A_{j-1} + C B_{j-1})

so the last sample satisfies ``S / C = b[0] / a[0]``, which the inverse transform peels off.
A real filter ``h`` gives ``b = i sin(θ/2) h`` and a pulse along x; a minimum-phase ``h``
(energy at small ``k``) puts the peak of the pulse at its end.
"""

from __future__ import annotations

import math
from typing import Literal

import torch

from mr1.seq.events import RF, Scalar, as_float64
from mr1.seq.pulses import _dwell
from mr1.seq.rf._common import designed_rf, samples_of
from mr1.seq.rf._profile import profile
from mr1.seq.system import Opts

Filter = Literal['ls', 'ms', 'min', 'max']
"""SLR filter: least squares (linear phase), windowed sinc, minimum or maximum phase."""

_RIPPLES = {  # Pauly 1991, table 1: filter ripples (passband, stopband) from the profile ripples
    'excitation': lambda d1, d2: (math.sqrt(d1 / 2), d2 / math.sqrt(2)),
    'refocusing': lambda d1, d2: (d1 / 4, math.sqrt(d2)),
    'inversion': lambda d1, d2: (d1 / 8, math.sqrt(d2 / 2)),
    'saturation': lambda d1, d2: (d1 / 2, math.sqrt(d2)),
}


def _dinf(d1: float, d2: float) -> float:
    """Get the transition width factor of an optimal filter with ripples `d1`, `d2` (Pauly's ``dinf``)."""
    l1, l2 = math.log10(d1), math.log10(d2)
    return (5.309e-3 * l1 * l1 + 7.114e-2 * l1 - 4.761e-1) * l2 + (-2.66e-3 * l1 * l1 - 5.941e-1 * l1 - 4.278e-1)


def firls(n: int, bands: list[tuple[float, float]], desired: list[float], weight: list[float]) -> torch.Tensor:
    """Design a linear-phase FIR filter by weighted least squares over bands, like ``scipy.signal.firls``.

    Minimizes ``Σ_b weight_b ∫_band (H(ν) - desired_b)² dν`` for the zero-phase response ``H``
    of a symmetric filter, in closed form.

    Parameters
    ----------
    n
        Number of taps, odd or even.
    bands
        Band edges [cycles/sample] in [0, 0.5].
    desired
        Constant desired response of each band.
    weight
        Weight of each band.

    Returns
    -------
        Filter taps `(n,)`, float64.
    """
    half = (n + 1) // 2
    t = torch.arange(half, dtype=torch.float64) + (0.0 if n % 2 else 0.5)  # |tap index - center|

    def integral(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
        """∫ cos(2πν x) dν over [low, high]."""
        return 2 * high * torch.sinc(2 * high * x) - 2 * low * torch.sinc(2 * low * x)

    gram = torch.zeros(half, half, dtype=torch.float64)
    rhs = torch.zeros(half, dtype=torch.float64)
    for (low, high), d, w in zip(bands, desired, weight, strict=True):
        gram += w / 2 * (integral(t[:, None] - t, low, high) + integral(t[:, None] + t, low, high))
        rhs += w * d * integral(t, low, high)
    coefficient = torch.linalg.lstsq(gram, rhs[:, None], driver='gelsd').solution[:, 0]
    if n % 2:
        return torch.cat((coefficient.flip(0)[:-1] / 2, coefficient[:1], coefficient[1:] / 2))
    return torch.cat((coefficient.flip(0), coefficient)) / 2


def _fft_size(n: int) -> int:
    return max(8192, 1 << (16 * n - 1).bit_length())


def _minimum_phase(magnitude: torch.Tensor, n: int) -> torch.Tensor:
    """Get the first `n` taps of the minimum-phase filter with the `magnitude` response on the FFT grid (cepstrum)."""
    size = len(magnitude)
    cepstrum = torch.fft.ifft(torch.log(magnitude)).real
    fold = torch.zeros(size, dtype=torch.float64, device=magnitude.device)
    fold[0], fold[size // 2] = 1, 1
    fold[1 : size // 2] = 2
    return torch.fft.ifft(torch.exp(torch.fft.fft(cepstrum * fold)))[:n]


def _windowed_sinc(n: int, time_bw_product: float) -> torch.Tensor:
    """Hamming-windowed sinc of `n` taps with `time_bw_product` zero crossings, passband 1 (Pauly's ``msinc``)."""
    x = (torch.arange(n, dtype=torch.float64) - n / 2) / (n / 2)
    m = time_bw_product / 4
    return torch.sinc(2 * m * x) * (0.54 + 0.46 * torch.cos(math.pi * x)) * 4 * m / n


def slr_filter(
    n: int,
    time_bw_product: float,
    filter_type: Filter = 'ls',
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
) -> torch.Tensor:
    """Design the filter of an SLR pulse: passband 1 up to ``time_bw_product / 2`` cycles per pulse, then 0.

    Parameters
    ----------
    n
        Number of taps, the samples of the pulse.
    time_bw_product
        Time-bandwidth product: full width of the passband at half height times the duration.
    filter_type
        ``'ls'``: least squares, linear phase; ``'ms'``: Hamming-windowed sinc; ``'min'``,
        ``'max'``: minimum and maximum phase (least squares design of the squared magnitude).
    passband_ripple, stopband_ripple
        Ripples of the filter.

    Returns
    -------
        Filter taps `(n,)`, complex128.
    """
    d1, d2 = passband_ripple, stopband_ripple
    if filter_type == 'ms':
        return _windowed_sinc(n, time_bw_product).to(torch.complex128)
    if filter_type == 'ls':
        width = _dinf(d1, d2) / time_bw_product
        edges = ((1 - width) * time_bw_product / (2 * n), (1 + width) * time_bw_product / (2 * n))
        if not 0 < edges[0] < edges[1] < 0.5:
            raise ValueError('The time-bandwidth product is too large for the number of samples')
        return firls(n, [(0.0, edges[0]), (edges[1], 0.5)], [1.0, 0.0], [1.0, d1 / d2]).to(torch.complex128)
    if filter_type in ('min', 'max'):
        # Design the squared magnitude, linear phase with 2n - 1 taps, then take its minimum-phase root.
        squared_d1, squared_d2 = 2 * d1, d2 * d2 / 2
        width = _dinf(squared_d1, squared_d2) / 2 / time_bw_product
        edges = ((1 - width) * time_bw_product / (2 * n), (1 + width) * time_bw_product / (2 * n))
        if not 0 < edges[0] < edges[1] < 0.5:
            raise ValueError('The time-bandwidth product is too large for the number of samples')
        taps = 2 * n - 1
        squared = firls(taps, [(0.0, edges[0]), (edges[1], 0.5)], [1.0, 0.0], [1.0, squared_d1 / squared_d2])
        size = _fft_size(taps)
        frequency = torch.fft.fftfreq(size, dtype=torch.float64)
        response = (
            torch.fft.fft(squared, size) * torch.polar(torch.ones_like(frequency), 2 * math.pi * frequency * (n - 1))
        ).real
        response = response - response.min() * 1.000001  # non-negative, as sigpy's fmp
        taps_min = _minimum_phase(response.sqrt(), n)
        return taps_min.flip(0) if filter_type == 'max' else taps_min
    raise ValueError(f"Unknown SLR filter {filter_type!r}; use 'ls', 'ms', 'min' or 'max'")


def b_to_a(b: torch.Tensor) -> torch.Tensor:
    """Get the minimum-phase Cayley-Klein polynomial ``A`` with ``|A|² + |B|² = 1`` (sigpy's ``b2a``).

    Parameters
    ----------
    b
        Coefficients of ``B`` `(n,)`: ``b[k]`` of ``z^{-(k+1)}``.

    Returns
    -------
        Coefficients of ``A`` `(n,)`: ``a[k]`` of ``z^{-k}``.
    """
    n = len(b)
    magnitude = torch.fft.fft(b, _fft_size(n)).abs()
    peak = magnitude.max()
    magnitude = torch.where(peak >= 1, magnitude / (peak + 1e-7), magnitude)
    return _minimum_phase(torch.sqrt((1 - magnitude**2).clamp_min(1e-24)), n)


def ab_to_rotation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Get the complex rotation of each sample [rad] from the Cayley-Klein polynomials (inverse SLR, ``ab2rf``).

    Parameters
    ----------
    a, b
        Coefficients `(n,)`: ``a[k]`` of ``z^{-k}``, ``b[k]`` of ``z^{-(k+1)}``.

    Returns
    -------
        Rotation ``θ exp(iφ)`` of each sample in time order `(n,)`.
    """
    a, b = a.to(torch.complex128), b.to(torch.complex128)
    rotations = []
    for _ in range(len(a)):
        ratio = b[0] / a[0]  # S / C of the last sample
        norm = ratio.abs()
        rotations.append(-1j * ratio * torch.where(norm > 0, 2 * torch.atan(norm) / torch.where(norm > 0, norm, 1), 2))
        c = torch.rsqrt(1 + norm**2)
        s = ratio * c
        a, b = (c * a + s.conj() * b)[:-1], (c * b - s * a)[1:]
    return torch.stack(rotations).flip(0)


def rotation_to_ab(rotation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the Cayley-Klein polynomials of a pulse from the complex rotation of each sample [rad] (forward SLR).

    Parameters
    ----------
    rotation
        Rotation ``θ exp(iφ)`` of each sample in time order `(n,)`.

    Returns
    -------
        Coefficients ``a`` `(n,)` of ``z^{-k}`` and ``b`` `(n,)` of ``z^{-(k+1)}``.
    """
    rotation = rotation.to(torch.complex128)
    n = len(rotation)
    a = torch.zeros(n + 1, dtype=torch.complex128, device=rotation.device)
    b = torch.zeros_like(a)
    a[0] = 1
    for x in rotation:
        angle = x.abs()
        c = torch.cos(angle / 2)
        s = 1j * x * torch.sinc(angle / (2 * math.pi)) / 2  # i exp(iφ) sin(θ/2)
        shifted = s * a + c * b  # times 1/z: one coefficient later
        a, b = c * a - s.conj() * b, torch.cat((shifted.new_zeros(1), shifted[:-1]))
    return a[:n], b[1:]


def isodelay(rf: RF, bandwidth: float) -> torch.Tensor:
    """Get the time [s] after the pulse start that its passband refocuses to: the best linear fit of the phase.

    Parameters
    ----------
    rf
        The pulse.
    bandwidth
        Bandwidth of the pulse [Hz]; the fit spans the inner 80 % of it, around the RF frequency.

    Returns
    -------
        The isodelay, 0-d float64.
    """
    duration = rf.duration
    offset = torch.linspace(-0.4 * bandwidth, 0.4 * bandwidth, 81, dtype=torch.float64)
    zero = torch.zeros((), dtype=torch.float64)
    at_end = rf.replace(center=duration, delay=zero, freq_offset=zero, phase_offset=zero, freq_ppm=zero, phase_ppm=zero)
    phase = profile(at_end, offset=offset)
    step = phase.phase.diff()
    unwrapped = torch.cat(
        (phase.phase[:1], phase.phase[0] + torch.cumsum(step - 2 * math.pi * torch.round(step / (2 * math.pi)), 0))
    )
    weight = phase.flip_angle.detach()
    centered = offset - (weight * offset).sum() / weight.sum()
    slope = (weight * centered * unwrapped).sum() / (weight * centered**2).sum()  # [rad/Hz]
    # Referenced to t instead of the end, the phase gains 2π f (t - end): flat for t = end - slope / 2π.
    return (duration - slope / (2 * math.pi)).detach()


def slr(
    flip_angle: Scalar,
    duration: float,
    *,
    time_bw_product: float = 4.0,
    use: Literal['excitation', 'refocusing', 'inversion', 'saturation'] = 'excitation',
    filter_type: Filter = 'ls',
    passband_ripple: float = 0.01,
    stopband_ripple: float = 0.01,
    dwell: float | None = None,
    delay: float | None = None,
    freq_offset: Scalar = 0.0,
    phase_offset: Scalar = 0.0,
    freq_ppm: Scalar = 0.0,
    phase_ppm: Scalar = 0.0,
    system: Opts | None = None,
) -> RF:
    """Design a Shinnar-Le Roux pulse, like sigpy's ``dzrf``, with the flip angle scaled in.

    The filter has its passband up to ``time_bw_product / (2 duration)`` [Hz]; the ripples
    are those of the profile the `use` refers to (Pauly 1991, table 1): Mxy for excitation and
    saturation (Mz), the spin-echo coefficient for refocusing, Mz for inversion. Linear-phase
    pulses are centered; minimum- and maximum-phase pulses have their center at their `isodelay`.
    Play it with `slice_select` for a slice.

    Parameters
    ----------
    flip_angle
        Flip angle [rad] in the passband.
    duration
        Duration [s], a multiple of `dwell`.
    time_bw_product
        Duration times the full width of the passband at half height.
    use
        What the pulse is for; selects the ripple relations and is set as the RF use.
    filter_type
        ``'ls'`` (least squares, linear phase), ``'ms'`` (windowed sinc), ``'min'`` or ``'max'``
        (minimum or maximum phase), see `slr_filter`.
    passband_ripple, stopband_ripple
        Ripples of the profile.
    dwell
        Sample spacing [s]; None: the RF raster of `system`.
    delay
        Delay after the start of the block [s]; None: the RF dead time.
    freq_offset, phase_offset, freq_ppm, phase_ppm
        Frequency [Hz] and phase [rad] offsets, and their parts relative to the Larmor frequency [ppm].
    system
        System limits; None: the defaults.

    Returns
    -------
        The pulse.
    """
    if use not in _RIPPLES:
        raise ValueError(f'Unknown use {use!r} of an SLR pulse; use one of {", ".join(_RIPPLES)}')
    system = system or Opts()
    dwell = _dwell(dwell, system)
    n = samples_of(duration, dwell)
    d1, d2 = _RIPPLES[use](passband_ripple, stopband_ripple)
    h = slr_filter(n, time_bw_product, filter_type, d1, d2)
    b = 1j * torch.sin(as_float64(flip_angle) / 2) * h
    rotation = ab_to_rotation(b_to_a(b), b)
    rf = designed_rf(
        rotation,
        dwell,
        duration / 2,
        delay=delay,
        freq_offset=freq_offset,
        phase_offset=phase_offset,
        freq_ppm=freq_ppm,
        phase_ppm=phase_ppm,
        system=system,
        use=use,
    )
    if filter_type in ('min', 'max'):  # move the center, and with it the profile phase, to the isodelay
        center = isodelay(rf, time_bw_product / duration)
        carrier = (-2 * math.pi * (center - rf.center) * rf.freq_offset).to(rf.signal.device)
        rf.signal = rf.signal * torch.polar(torch.ones_like(carrier), carrier)
        rf.phase_ppm = rf.phase_ppm - 2 * math.pi * (center - rf.center) * rf.freq_ppm
        rf.center = center
    return rf
