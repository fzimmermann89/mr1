"""Event constructors with the names and arguments of pypulseq's, returning mr1's event classes.

Timing (rasters, ramp times) is computed in Python floats; amplitudes and shapes are tensors computed
from the arguments, so a tensor flip angle or area stays differentiable.
"""

from __future__ import annotations

import math
from collections.abc import Sequence as SequenceType
from typing import Literal

import torch

from mr1._warn import warn
from mr1.seq.events import (
    ADC,
    EPS,
    RF,
    TRIGGER_CHANNELS,
    ArbitraryGradient,
    Delay,
    Gradient,
    Label,
    Scalar,
    SoftDelay,
    TrapezoidGradient,
    Trigger,
    as_float64,
)
from mr1.seq.system import Opts, round_to_raster


def _shortest_for_area(area: float, max_slew: float, max_grad: float, raster: float) -> tuple[float, float, float]:
    """Rise, flat and fall time of the shortest trapezoid with this area."""
    rise = max(math.ceil(math.sqrt(abs(area) / max_slew) / raster) * raster, raster)
    effective = rise
    if abs(area / rise) > max_grad + EPS:
        effective = math.ceil(abs(area) / max_grad / raster) * raster
        rise = max(math.ceil(abs(area / effective) / max_slew / raster) * raster, raster)
    return rise, effective - rise, rise


def check_gradient_limits(
    grad: Gradient,
    system: Opts,
    max_grad: float | None = None,
    max_slew: float | None = None,
    what: str = 'gradient',
) -> None:
    """Raise if the corners of a gradient are non-finite or exceed the amplitude or slew rate limit."""
    max_grad = system.max_grad if max_grad is None else max_grad
    max_slew = system.max_slew if max_slew is None else max_slew
    times, values = grad.corners()
    times_d, values_d = times.detach(), values.detach()
    if not (torch.isfinite(times_d).all() and torch.isfinite(values_d).all()):
        raise ValueError(f'{what}: gradient times and values must be finite')
    dt, dv = times_d.diff(), values_d.diff()
    if bool((dt < -EPS).any()):
        raise ValueError(f'{what}: gradient corner times must not decrease')
    if bool(((dt <= 0) & (dv.abs() > EPS)).any()):
        raise ValueError(f'{what}: infinite slew rate (nonzero amplitude step in zero time)')
    peak = float(values_d.abs().max())
    slew = float((dv[dt > 0] / dt[dt > 0]).abs().max()) if bool((dt > 0).any()) else 0.0
    if not peak <= max_grad + EPS:
        raise ValueError(f'{what}: the amplitude {peak:.0f} Hz/m exceeds the maximum {max_grad:.0f} Hz/m')
    if not slew <= max_slew * (1 + EPS):
        raise ValueError(f'{what}: the slew rate {slew:.0f} Hz/m/s exceeds the maximum {max_slew:.0f} Hz/m/s')


def make_trapezoid(
    channel: str,
    *,
    amplitude: Scalar | None = None,
    area: Scalar | None = None,
    delay: Scalar = 0.0,
    duration: Scalar | None = None,
    fall_time: Scalar | None = None,
    flat_area: Scalar | None = None,
    flat_time: Scalar | None = None,
    max_grad: float | None = None,
    max_slew: float | None = None,
    rise_time: Scalar | None = None,
    system: Opts | None = None,
) -> TrapezoidGradient:
    """Create a trapezoidal gradient, like ``pypulseq.make_trapezoid``.

    Give one of: `area` (shortest), `area` and `duration` (and `rise_time`), `area`,
    `flat_time` and `rise_time`; `amplitude` and `duration` or `flat_time`; `flat_area` and `flat_time`.

    Parameters
    ----------
    channel
        ``'x'``, ``'y'`` or ``'z'``.
    amplitude
        Flat-top amplitude [Hz/m].
    area
        Total area [1/m].
    delay
        Delay after the start of the block [s].
    duration
        Rise, flat and fall time together [s].
    fall_time, rise_time
        Ramp times [s]; one sets both.
    flat_area
        Area of the flat top [1/m].
    flat_time
        Flat-top time [s]; 0 for a triangle.
    max_grad, max_slew
        Limits [Hz/m, Hz/m/s]; None: those of `system`.
    system
        System limits.
    """
    delay = float(delay)
    duration = None if duration is None else float(duration)
    fall_time = None if fall_time is None else float(fall_time)
    flat_time = None if flat_time is None else float(flat_time)
    rise_time = None if rise_time is None else float(rise_time)
    system = system or Opts()
    max_grad = system.max_grad if max_grad is None else max_grad
    max_slew = system.max_slew if max_slew is None else max_slew
    raster = system.grad_raster_time
    if not (math.isfinite(delay) and delay >= 0):
        raise ValueError('The delay must be finite and nonnegative')
    if duration is not None and not (math.isfinite(duration) and duration > 0):
        raise ValueError('The duration must be finite and positive')
    for name, value in (('rise_time', rise_time), ('fall_time', fall_time), ('flat_time', flat_time)):
        if value is not None and not (math.isfinite(value) and value >= 0):
            raise ValueError(f'{name} must be finite and nonnegative')

    def shortest_ramp(amplitude: Scalar) -> float:
        return max(round_to_raster(abs(float(as_float64(amplitude).detach())) / max_slew, raster, 'ceil'), raster)

    given = rise_time if fall_time is None else fall_time  # one ramp time gives both
    ramps: tuple[float, float] | None = None
    if given is not None:
        ramps = (given if rise_time is None else rise_time, given)
    if duration is not None and flat_time is not None:
        raise ValueError("Give either 'duration' or 'flat_time', not both")
    if sum(v is not None for v in (area, flat_area, amplitude)) != 1:
        raise ValueError("Give exactly one of 'area', 'flat_area' and 'amplitude'")
    if flat_time is not None and flat_area is None and amplitude is None and (ramps is None or area is None):
        raise ValueError('With flat_time, give flat_area, amplitude, or rise_time and area')

    flat: float
    if area is not None:
        area_value = float(as_float64(area).detach())
        if duration is not None:
            if ramps is None:
                rise, shortest_flat, fall = _shortest_for_area(area_value, max_slew, max_grad, raster)
                if duration < rise + shortest_flat + fall - EPS:
                    minimum = round((rise + shortest_flat + fall) * 1e6)
                    raise ValueError(f'The area is too large for this duration; the minimum duration is {minimum} us')
                ramps = (rise, fall)
            elif duration < sum(ramps) - EPS:
                raise ValueError('The duration is too short for the rise and fall times')
            flat = max(duration - sum(ramps), 0.0)
        elif flat_time is not None and ramps is not None:
            flat = flat_time
        else:
            if ramps is not None:
                warn('The rise and fall times are ignored for the shortest trapezoid of an area')
            rise, flat, fall = _shortest_for_area(area_value, max_slew, max_grad, raster)
            ramps = (rise, fall)
        effective = flat + sum(ramps) / 2
        if not effective > 0:
            raise ValueError('The trapezoid must have positive effective duration')
        peak_amplitude = as_float64(area) / effective
    elif flat_area is not None:
        if flat_time is None:
            raise ValueError('With flat_area, give flat_time (not duration)')
        if not flat_time > 0:
            raise ValueError('With flat_area, flat_time must be positive')
        flat = flat_time
        peak_amplitude = as_float64(flat_area) / flat
    else:
        assert amplitude is not None  # exactly one of the three, checked above
        peak_amplitude = as_float64(amplitude)
        if ramps is None:
            ramp = shortest_ramp(peak_amplitude)
            ramps = (ramp, ramp)
        if duration is not None:
            if duration < sum(ramps) - EPS:
                raise ValueError('The duration is too short for the rise and fall times')
            flat = max(duration - sum(ramps), 0.0)
        elif flat_time is not None:
            flat = flat_time
        else:
            raise ValueError('With amplitude, give duration or flat_time')

    if ramps is None:
        ramp = shortest_ramp(peak_amplitude)
        ramps = (ramp, ramp)
    grad = TrapezoidGradient(
        peak_amplitude,
        as_float64(ramps[0]),
        as_float64(flat),
        as_float64(ramps[1]),
        delay=as_float64(delay),
        channel=channel,
    )
    check_gradient_limits(grad, system, max_grad, max_slew, 'make_trapezoid')
    return grad


def make_arbitrary_grad(
    channel: str,
    waveform: torch.Tensor | SequenceType[float],
    *,
    first: Scalar | None = None,
    last: Scalar | None = None,
    delay: Scalar = 0.0,
    max_grad: float | None = None,
    max_slew: float | None = None,
    system: Opts | None = None,
    oversampling: bool = False,
) -> ArbitraryGradient:
    """Create an arbitrary gradient on the gradient raster, like ``pypulseq.make_arbitrary_grad``.

    Parameters
    ----------
    channel
        ``'x'``, ``'y'`` or ``'z'``.
    waveform
        Samples [Hz/m] at the raster centers, or every half raster step with `oversampling`.
    first, last
        Values at the start and end [Hz/m]; None: extrapolated.
    delay
        Delay after the start of the block [s].
    max_grad, max_slew
        Limits [Hz/m, Hz/m/s]; None: those of `system`.
    system
        System limits.
    oversampling
        Samples at every half raster step.
    """
    delay = float(delay)
    if not delay >= 0:
        raise ValueError('The delay must be nonnegative')
    system = system or Opts()
    wave = torch.as_tensor(waveform, dtype=torch.float64).flatten()
    if len(wave) == 0:
        raise ValueError('The waveform must not be empty')
    if len(wave) < 2 and (first is None or last is None):
        raise ValueError('A waveform of one sample needs first and last')

    def extrapolate(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return 2 * a - b if oversampling else (3 * a - b) / 2

    first_value = extrapolate(wave[0], wave[1]) if first is None else as_float64(first)
    last_value = extrapolate(wave[-1], wave[-2]) if last is None else as_float64(last)
    if oversampling and len(wave) % 2 == 0:
        raise ValueError('An oversampled waveform needs an odd number of samples')
    grad = ArbitraryGradient(
        wave,
        first_value,
        last_value,
        oversampled=oversampling,
        dwell=as_float64(system.grad_raster_time / 2 if oversampling else system.grad_raster_time),
        delay=as_float64(delay),
        channel=channel,
    )
    check_gradient_limits(grad, system, max_grad, max_slew, 'make_arbitrary_grad')
    return grad


def make_extended_trapezoid(
    channel: str,
    amplitudes: torch.Tensor | SequenceType[float],
    times: torch.Tensor | SequenceType[float],
    *,
    max_grad: float | None = None,
    max_slew: float | None = None,
    system: Opts | None = None,
) -> ArbitraryGradient:
    """Create a piecewise-linear gradient through corner points, like ``pypulseq.make_extended_trapezoid``.

    Parameters
    ----------
    channel
        ``'x'``, ``'y'`` or ``'z'``.
    amplitudes
        Values at the corners [Hz/m].
    times
        Corner times [s] on the gradient raster, increasing; the first becomes the delay.
    max_grad, max_slew
        Limits [Hz/m, Hz/m/s]; None: those of `system`.
    system
        System limits.
    """
    system = system or Opts()
    raster = system.grad_raster_time
    values = torch.as_tensor(amplitudes, dtype=torch.float64).flatten()
    corners = torch.as_tensor(times, dtype=torch.float64).flatten()
    if len(values) != len(corners) or len(corners) < 2:
        raise ValueError('An extended trapezoid needs matching amplitudes and times, at least two of each')
    if bool((corners.diff() <= 0).any()) or float(corners[0]) < 0:
        raise ValueError('The times must be nonnegative and increasing')
    if bool(((corners / raster).round() * raster - corners).abs().max() > EPS):
        raise ValueError('All times must lie on the gradient raster')
    delay = round(float(corners[0]) / raster) * raster
    grad = ArbitraryGradient(
        values,
        values[0],
        values[-1],
        time=corners - delay,
        dwell=as_float64(raster),
        delay=as_float64(delay),
        channel=channel,
    )
    check_gradient_limits(grad, system, max_grad, max_slew, 'make_extended_trapezoid')
    return grad


def make_extended_trapezoid_area(
    channel: str,
    *,
    area: Scalar,
    first: Scalar,
    last: Scalar,
    duration: Scalar | None = None,
    max_grad: float | None = None,
    max_slew: float | None = None,
    system: Opts | None = None,
) -> ArbitraryGradient:
    """Create the shortest extended trapezoid from one amplitude to another with a given area.

    Like ``pypulseq.make_extended_trapezoid_area``: ramps from `first` to a plateau and on to
    `last`, on the gradient raster, with the lowest slew rates among the shortest solutions.
    The corners are ``grad.sample_times`` and ``grad.waveform``.

    Parameters
    ----------
    channel
        ``'x'``, ``'y'`` or ``'z'``.
    area
        Area [1/m].
    first, last
        Amplitudes at the start and end [Hz/m].
    duration
        Fixed duration [s], at least two gradient raster steps; None: the shortest.
    max_grad, max_slew
        Limits [Hz/m, Hz/m/s]; None: those of `system`.
    system
        System limits.
    """
    area_t, first_t, last_t = as_float64(area), as_float64(first), as_float64(last)
    area_val = float(area_t.detach())
    grad_start, grad_end = float(first_t.detach()), float(last_t.detach())  # the search runs on numbers
    duration = None if duration is None else float(as_float64(duration).detach())
    system = system or Opts()
    max_grad = system.max_grad if max_grad is None else max_grad
    max_slew = system.max_slew if max_slew is None else max_slew
    raster = system.grad_raster_time
    if not all(math.isfinite(v) for v in (area_val, grad_start, grad_end)):
        raise ValueError('area, first and last must be finite')
    if abs(grad_start) > max_grad + EPS or abs(grad_end) > max_grad + EPS:
        raise ValueError('first and last must not exceed max_grad')

    def ramp_steps(a: float, b: float) -> int:
        return 0 if math.isinf(max_slew) else math.ceil(abs(a - b) / max_slew / raster)

    def solve(steps: int) -> tuple[int, int, int, float] | None:
        """Ramp-up, flat and ramp-down steps and amplitude of the gentlest solution in ``steps`` raster steps."""
        candidates = []
        if math.isinf(max_slew):
            if steps >= 2:
                candidates.append((1, 1))
        else:
            for sign in (1, -1):  # plateau above or below
                up = round((steps * max_slew * raster - sign * grad_start + sign * grad_end) / (2 * max_slew * raster))
                if sign * (grad_start + sign * up * max_slew * raster) > max_grad + EPS:
                    up, down = ramp_steps(grad_start, sign * max_grad), ramp_steps(grad_end, sign * max_grad)
                else:
                    down = steps - up
                if up > 0 and down > 0 and up + down <= steps:
                    candidates.append((up, down))
        candidates += [(up, steps - up) for up in range(1, steps)]
        best = None
        for up, down in candidates:
            flat = steps - up - down
            if flat < 0:
                continue
            amplitude = -(up * raster * grad_start + down * raster * grad_end - 2 * area_val) / (
                (up + 2 * flat + down) * raster
            )
            slew_up = abs(grad_start - amplitude) / (up * raster)
            slew_down = abs(grad_end - amplitude) / (down * raster)
            valid = (
                abs(amplitude) <= max_grad + EPS
                and slew_up <= max_slew * (1 + EPS)
                and slew_down <= max_slew * (1 + EPS)
            )
            if valid and (best is None or slew_up + slew_down < best[0]):
                best = (slew_up + slew_down, up, flat, down, amplitude)
        return None if best is None else best[1:]

    if duration is None:
        shortest = max(ramp_steps(grad_end, grad_start), 2)
        longest = max(ramp_steps(0, grad_start), ramp_steps(0, grad_end), shortest)
        solution = next((s for steps in range(shortest, longest + 1) if (s := solve(steps)) is not None), None)
        if solution is None:
            while (solution := solve(longest)) is None:
                longest *= 2
            low, high = longest // 2, longest  # no solution at low, one at high
            while high - low > 1:
                middle = (low + high) // 2
                low, high = (low, middle) if solve(middle) is not None else (middle, high)
            solution = solve(high)
    else:
        steps = round(math.ceil(duration / raster - EPS))
        if steps < 2:
            raise ValueError(f'The duration {duration} s must be at least two gradient raster steps')
        solution = solve(steps)
        if solution is None:
            raise ValueError(f'No extended trapezoid of area {area_val} fits the duration {duration}')
    assert solution is not None
    up, flat, down, _ = solution
    amplitude_t = -(up * raster * first_t + down * raster * last_t - 2 * area_t) / ((up + 2 * flat + down) * raster)
    device = amplitude_t.device
    if flat > 0:
        times = torch.tensor([0, up, up + flat, up + flat + down], dtype=torch.float64, device=device) * raster
        amplitudes = torch.stack((first_t.to(device), amplitude_t, amplitude_t, last_t.to(device)))
    else:
        times = torch.tensor([0, up, up + down], dtype=torch.float64, device=device) * raster
        amplitudes = torch.stack((first_t.to(device), amplitude_t, last_t.to(device)))
    reached = float(torch.trapezoid(amplitudes.detach(), times.detach()))  # exact on the corners
    if abs(reached - area_val) > 1e-6 * max(abs(area_val), 1.0):
        raise ValueError(f'No extended trapezoid reaches the area {area_val}')
    return make_extended_trapezoid(channel, amplitudes, times, max_grad=max_grad, max_slew=max_slew, system=system)


def raise_delay_to_dead_time(event: RF | ADC) -> None:
    """Raise the delay of an RF pulse or ADC to its dead time with a warning, as pypulseq does."""
    if float(event.delay) < float(event.dead_time):
        name = 'RF' if isinstance(event, RF) else 'ADC'
        warn(
            f'{name} delay {float(event.delay) * 1e6:.2f} us is less than the dead time '
            f'{float(event.dead_time) * 1e6:.0f} us; the delay was increased to the dead time'
        )
        event.delay = event.dead_time


def make_adc(
    num_samples: int,
    *,
    delay: Scalar = 0.0,
    duration: Scalar | None = None,
    dwell: Scalar | None = None,
    freq_offset: Scalar = 0.0,
    phase_offset: Scalar = 0.0,
    system: Opts | None = None,
    freq_ppm: Scalar = 0.0,
    phase_ppm: Scalar = 0.0,
    phase_modulation: torch.Tensor | SequenceType[float] | None = None,
) -> ADC:
    """Create an ADC event, like ``pypulseq.make_adc``.

    Parameters
    ----------
    num_samples
        Number of samples.
    delay
        Delay after the start of the block [s]; at least the ADC dead time.
    duration, dwell
        Duration of all samples or the dwell time [s]; give one.
    freq_offset, phase_offset, freq_ppm, phase_ppm
        Frequency [Hz] and phase [rad] offsets, and their parts relative to the Larmor frequency [ppm].
    system
        System limits.
    phase_modulation
        Additional phase of each sample [rad].
    """
    delay = float(delay)
    if not delay >= 0:
        raise ValueError('The delay must be nonnegative')
    duration = None if duration is None else float(duration)
    dwell = None if dwell is None else float(dwell)
    system = system or Opts()
    if isinstance(num_samples, bool) or int(num_samples) != num_samples or num_samples <= 0:
        raise ValueError('num_samples must be a positive integer')
    if duration is not None and dwell is None:
        dwell = duration / num_samples
    elif dwell is None or duration is not None:
        raise ValueError('Give either dwell or duration')
    if not 0 < dwell < math.inf:
        raise ValueError('The dwell time and duration must be finite and positive')
    if phase_modulation is not None and len(phase_modulation) != num_samples:
        raise ValueError('The phase modulation needs one value per sample')
    adc = ADC(
        num_samples=int(num_samples),
        dwell=as_float64(dwell),
        delay=as_float64(delay),
        dead_time=as_float64(system.adc_dead_time),
        freq_offset=as_float64(freq_offset),
        phase_offset=as_float64(phase_offset),
        freq_ppm=as_float64(freq_ppm),
        phase_ppm=as_float64(phase_ppm),
        phase_modulation=None if phase_modulation is None else torch.as_tensor(phase_modulation, dtype=torch.float64),
    )
    raise_delay_to_dead_time(adc)
    return adc


def make_delay(duration: Scalar) -> Delay:
    """Create a delay: a minimum block duration [s], like ``pypulseq.make_delay``."""
    delay = as_float64(duration)
    if not float(delay.detach()) >= 0:
        raise ValueError('A delay must be nonnegative')
    return Delay(delay)


def make_label(label: str, value: int, operation: Literal['SET', 'INC'] = 'SET') -> Label:
    """Create a label operation: set a label to a value, or increment it.

    Parameters
    ----------
    label
        Label name, see `mr1.seq.events.LABEL_COUNTERS` and `mr1.seq.events.LABEL_FLAGS`.
    value
        Integer value to set or increment; booleans or 0/1 for flags.
    operation
        ``'SET'`` or ``'INC'``.
    """
    return Label(label, value, operation)


def make_trigger(
    channel: str, *, delay: Scalar = 0.0, duration: Scalar | None = None, system: Opts | None = None
) -> Trigger:
    """Create a trigger: wait for an input (``'physio1'``, ``'physio2'``) or send an output pulse.

    Parameters
    ----------
    channel
        Input ``'physio1'`` or ``'physio2'``; output ``'osc0'``, ``'osc1'`` or ``'ext1'``.
    delay
        Delay after the start of the block [s].
    duration
        Duration [s], at least the gradient raster time. None: the gradient raster time for
        inputs, 4 ms for outputs (as pypulseq).
    system
        System limits.
    """
    delay = float(delay)
    if not delay >= 0:
        raise ValueError('The delay must be nonnegative')
    duration = None if duration is None else float(duration)
    kind: Literal['input', 'output'] = 'input' if channel in TRIGGER_CHANNELS['input'] else 'output'
    raster = (system or Opts()).grad_raster_time
    duration = (raster if kind == 'input' else 4e-3) if duration is None else max(duration, raster)
    return Trigger(channel, delay=as_float64(delay), duration=as_float64(duration), kind=kind)


def make_soft_delay(
    hint: str,
    *,
    num_id: int | None = None,
    offset: Scalar = 0.0,
    factor: Scalar = 1.0,
    default_duration: Scalar = 10e-6,
) -> SoftDelay:
    """Create a soft delay, like ``pypulseq.make_soft_delay``: ``duration = input / factor + offset``.

    Parameters
    ----------
    hint
        Name shown on the scanner, without spaces.
    num_id
        Number of the soft delay; None: by hint.
    offset
        Offset [s].
    factor
        Divisor of the input, nonzero.
    default_duration
        Duration without operator input [s], positive.
    """
    if not hint or any(c.isspace() for c in hint):
        raise ValueError('A soft delay needs a hint without spaces')
    factor_t = as_float64(factor)
    default_t = as_float64(default_duration)
    if float(factor_t.detach()) == 0 or not float(default_t.detach()) > 0:
        raise ValueError('A soft delay needs a nonzero factor and a positive default duration')
    return SoftDelay(hint, num_id, offset=as_float64(offset), factor=factor_t, default_duration=default_t)
