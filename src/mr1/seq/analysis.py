"""Checks, RF and ADC times and the k-space trajectory of a sequence, like pypulseq's.

`check_timing` checks the timing alone; `check` also checks the played gradients and what the
Siemens interpreter needs.
"""

from __future__ import annotations

import itertools
import math
import numbers
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from mr1.seq.events import (
    EPS,
    GRADIENT_SLOTS,
    ArbitraryGradient,
    TrapezoidGradient,
    interp,
    pulse_role,
    rf_integrals,
    to_float,
)
from mr1.seq.system import Opts
from mr1.seq.timing import Timing

if TYPE_CHECKING:
    from mr1.seq.sequence import Sequence

_RASTER_TOLERANCE = 1e-6  # relative to the raster
"""Relative tolerance of raster checks, as pypulseq's."""


@dataclass(frozen=True)
class Issue:
    """A problem of one event in one block, or of the whole sequence, found by `check_timing` or `check`."""

    block: int
    """Index of the block (0-based); -1: the whole sequence."""
    event: str
    """``'block'``, ``'rf'``, ``'gx'``, ``'gy'``, ``'gz'``, ``'adc'``, ``'trigger'``, ``'soft_delay'``, ``'label'``,
    ``'gradients'`` (the played gradients, after the block rotation) or ``'definitions'``."""
    field: str
    """The field, e.g. ``'delay'``."""
    message: str
    """What is wrong."""

    def __str__(self) -> str:
        """Format as ``block 3, rf.delay: message``."""
        where = 'sequence' if self.block < 0 else f'block {self.block}'
        return f'{where}, {self.event}.{self.field}: {self.message}'


def effective_system(seq: Sequence) -> Opts:
    """Get ``seq.system``, else the default `Opts` with the rasters of ``seq.definitions``."""
    if seq.system is not None:
        return seq.system
    defaults, definitions = Opts(), seq.definitions
    grad, rf = definitions.get('GradientRasterTime'), definitions.get('RadiofrequencyRasterTime')
    adc, block = definitions.get('AdcRasterTime'), definitions.get('BlockDurationRaster')
    return Opts(
        grad_raster_time=defaults.grad_raster_time if grad is None else to_float(grad),
        rf_raster_time=defaults.rf_raster_time if rf is None else to_float(rf),
        adc_raster_time=defaults.adc_raster_time if adc is None else to_float(adc),
        block_duration_raster=defaults.block_duration_raster if block is None else to_float(block),
    )


def soft_delay_numbers(seq: Sequence) -> tuple[dict[str, int], list[Issue]]:
    """Get the number of each soft delay hint, as a written file has it: their `num_id`, else the lowest free number.

    Returns
    -------
        The number of each hint, and the blocks where a hint has two numbers or a number two hints.
    """
    hint_to_id: dict[str, int] = {}
    id_to_hint: dict[int, str] = {}
    issues: list[Issue] = []
    unnumbered: list[str] = []
    for i, block in enumerate(seq.blocks):
        if (soft := block.soft_delay) is None:
            continue
        if soft.num_id is None:
            unnumbered.append(soft.hint)
            continue
        if hint_to_id.setdefault(soft.hint, soft.num_id) != soft.num_id:
            message = f'soft delay {soft.hint!r} has conflicting num_ids {hint_to_id[soft.hint]} and {soft.num_id}'
            issues.append(Issue(i, 'soft_delay', 'num_id', message))
        if id_to_hint.setdefault(soft.num_id, soft.hint) != soft.hint:
            message = f'soft delay {soft.num_id} has conflicting hints {id_to_hint[soft.num_id]!r} and {soft.hint!r}'
            issues.append(Issue(i, 'soft_delay', 'hint', message))
    free = (n for n in itertools.count() if n not in id_to_hint)
    for hint in dict.fromkeys(unnumbered):
        if hint not in hint_to_id:
            hint_to_id[hint] = next(free)
    return hint_to_id, issues


def check_timing(seq: Sequence) -> list[Issue]:
    """Check rasters, dead times, ringdown times and soft delays, like ``pypulseq.check_timing``.

    The system is ``seq.system``, or rasters from ``seq.definitions``, else the default `Opts`.

    Returns
    -------
        The problems found; none: the timing is valid.
    """
    system = effective_system(seq)
    errors: list[Issue] = []

    def raster(block: int, event: str, field: str, value: float, step: float | None, name: str) -> None:
        if not math.isfinite(value):
            errors.append(Issue(block, event, field, f'{value} is not finite'))
            return
        if step is None:  # continuous
            return
        steps = value / step
        if abs(steps - round(steps)) >= _RASTER_TOLERANCE:
            nearest = round(steps) * step
            message = f'{value * 1e6:.3f} us is not on the {name} (nearest {nearest * 1e6:.3f} us)'
            errors.append(Issue(block, event, field, message))

    def nonnegative(block: int, event: str, field: str, value: float) -> None:
        if value < -EPS:
            errors.append(Issue(block, event, field, f'negative {field} {value * 1e6:.3f} us'))

    soft_defaults: dict[str, float] = {}
    for i, block in enumerate(seq.blocks):
        duration = to_float(block.duration)
        nonnegative(i, 'block', 'duration', duration)
        raster(i, 'block', 'duration', duration, system.block_duration_raster, 'block duration raster')
        if block.min_duration is not None:
            nonnegative(i, 'block', 'min_duration', to_float(block.min_duration))
        if (rf := block.rf) is not None:
            nonnegative(i, 'rf', 'delay', to_float(rf.delay))
            raster(i, 'rf', 'delay', to_float(rf.delay), system.rf_raster_time, 'RF raster')
            raster(i, 'rf', 'duration', to_float(rf.duration), system.rf_raster_time, 'RF raster')
            if to_float(rf.delay) < system.rf_dead_time - EPS:
                message = f'delay {to_float(rf.delay) * 1e6:.3f} us < RF dead time {system.rf_dead_time * 1e6:.0f} us'
                errors.append(Issue(i, 'rf', 'delay', message))
            end = to_float(rf.delay + rf.duration)
            if end + system.rf_ringdown_time > duration + EPS:
                message = (
                    f'the pulse ends at {end * 1e6:.3f} us, less than the RF ringdown time '
                    f'{system.rf_ringdown_time * 1e6:.0f} us before the block end {duration * 1e6:.3f} us'
                )
                errors.append(Issue(i, 'rf', 'duration', message))
        for name in GRADIENT_SLOTS.values():
            grad = getattr(block, name)
            if grad is None:
                continue
            nonnegative(i, name, 'delay', to_float(grad.delay))
            raster(i, name, 'delay', to_float(grad.delay), system.grad_raster_time, 'gradient raster')
            if isinstance(grad, TrapezoidGradient):
                for field in ('rise_time', 'flat_time', 'fall_time'):
                    value = to_float(getattr(grad, field))
                    nonnegative(i, name, field, value)
                    raster(i, name, field, value, system.grad_raster_time, 'gradient raster')
            elif isinstance(grad, ArbitraryGradient):
                raster(i, name, 'duration', to_float(grad.duration), system.grad_raster_time, 'gradient raster')
                if grad.time is not None:
                    for t in grad.time.detach().tolist():
                        nonnegative(i, name, 'time', to_float(t))
                        raster(i, name, 'time', to_float(t), system.grad_raster_time, 'gradient raster')
                elif system.grad_raster_time is not None and not math.isclose(
                    to_float(grad.dwell) * (2 if grad.oversampled else 1), system.grad_raster_time
                ):
                    message = f'dwell {to_float(grad.dwell) * 1e6:g} us, not on the gradient raster'
                    errors.append(Issue(i, name, 'dwell', f'{message} {system.grad_raster_time * 1e6:g} us'))
        if (adc := block.adc) is not None:
            nonnegative(i, 'adc', 'delay', to_float(adc.delay))
            raster(i, 'adc', 'delay', to_float(adc.delay), system.rf_raster_time, 'RF raster')
            if to_float(adc.dwell) <= 0:
                errors.append(Issue(i, 'adc', 'dwell', f'non-positive dwell {to_float(adc.dwell) * 1e6:.3f} us'))
            else:
                raster(i, 'adc', 'dwell', to_float(adc.dwell), system.adc_raster_time, 'ADC raster')
            if to_float(adc.delay) < system.adc_dead_time - EPS:
                message = (
                    f'delay {to_float(adc.delay) * 1e6:.3f} us < ADC dead time {system.adc_dead_time * 1e6:.0f} us'
                )
                errors.append(Issue(i, 'adc', 'delay', message))
            end = to_float(adc.delay) + adc.num_samples * to_float(adc.dwell)
            if end + system.adc_dead_time > duration + EPS:
                message = f'the samples end at {end * 1e6:.3f} us, within the ADC dead time of the block end'
                errors.append(Issue(i, 'adc', 'duration', message))
        for trigger in block.triggers:
            nonnegative(i, 'trigger', 'delay', to_float(trigger.delay))
            nonnegative(i, 'trigger', 'duration', to_float(trigger.duration))
            raster(i, 'trigger', 'delay', to_float(trigger.delay), system.grad_raster_time, 'gradient raster')
            raster(i, 'trigger', 'duration', to_float(trigger.duration), system.grad_raster_time, 'gradient raster')
        if (soft := block.soft_delay) is not None:
            if any(e is not None for e in (block.rf, block.gx, block.gy, block.gz, block.adc)):
                errors.append(Issue(i, 'soft_delay', 'block', 'a soft delay needs a block without events'))
            if block.min_duration is not None:
                message = 'a soft delay sets the block duration; the block cannot have a minimum duration'
                errors.append(Issue(i, 'soft_delay', 'block', message))
            if duration <= 0 or to_float(soft.end) <= 0:
                errors.append(Issue(i, 'soft_delay', 'duration', 'soft delay duration must be positive'))
            elif any(to_float(trigger.end) > to_float(soft.end) + EPS for trigger in block.triggers):
                message = 'the triggers end after the soft delay, so the soft delay does not set the duration'
                errors.append(Issue(i, 'soft_delay', 'duration', message))
            if to_float(soft.factor) == 0:
                errors.append(Issue(i, 'soft_delay', 'factor', 'the factor is zero'))
            else:
                default = (duration - to_float(soft.offset)) * to_float(soft.factor)
                if abs(soft_defaults.setdefault(soft.hint, default) - default) > 1e-7:
                    message = f'soft delay {soft.hint}: the default input differs from that of earlier blocks'
                    errors.append(Issue(i, 'soft_delay', 'duration', message))
    return sorted(errors + soft_delay_numbers(seq)[1], key=lambda issue: issue.block)


_SIEMENS_RASTER = 10e-6
"""The gradient raster of the Siemens interpreter [s]: block durations and ADC segments are multiples of it."""
_SIEMENS_UNKNOWN_LABELS = ('TRID', 'OFF')
"""Labels of Pulseq 1.5 that the Siemens interpreter (1.5.1, 2025-04-11) does not know."""


def check(seq: Sequence, interpreter: Literal['siemens'] | None = 'siemens') -> list[Issue]:
    """Check the timing, the played gradients, and what the interpreter needs.

    - Timing: `check_timing`.
    - Gradients, on each physical axis after the block rotation: continuous between blocks (jumps up to
      one raster step at the maximum slew rate, as Pulseq MATLAB allows), within a block (a gradient that
      starts after the block start or ends before the block end does so at zero), zero at the start and end of
      the sequence, finite, and within the gradient and slew limits of the system.
    - ``'siemens'``: the rules of the Siemens interpreter (1.5.1): block durations on its 10 us raster; the
      ADC samples plus 10 us within the block; ADCs with an even number of samples, in at most 128 equal
      segments of at most ``MaxAdcSegmentLength`` samples (one segment of at most 8192 samples without the
      definition), each segment an even number of samples, a multiple of ``ReadoutOversamplingFactor`` and, with
      several segments, a multiple of 10 us long; dwell times in whole ns; one trigger per block; at most 4
      soft delays, with offsets in whole us and nonzero integer factors; arbitrary gradients on a 10 us raster;
      at most 32 echo times; no labels it does not know (``TRID``, ``OFF``); no ADC phase modulation (it plays
      only the phase offset); no block rotations (its build of 2025-04-11 reads matrices, not quaternions).

    Parameters
    ----------
    seq
        The sequence; the system is ``seq.system``, else the default `Opts` with the rasters of the definitions.
    interpreter
        The interpreter whose rules to check; None: only timing and gradients.

    Returns
    -------
        The problems found, by block; none: the sequence is valid.
    """
    if interpreter not in ('siemens', None):
        raise ValueError(f"The interpreter is 'siemens' or None, got {interpreter!r}")
    system = effective_system(seq)
    issues = check_timing(seq) + _check_gradients(seq, system)
    if interpreter == 'siemens':
        issues += _check_siemens(seq, system)
    return sorted(issues, key=lambda issue: issue.block)


def _check_gradients(seq: Sequence, system: Opts) -> list[Issue]:
    """Check continuity, amplitude and slew rate of the played gradients, see `check`."""
    issues: list[Issue] = []
    step = 1e-6 * system.max_grad  # within a block
    jump = max(system.max_slew * (system.grad_raster_time or 0.0), step)  # between blocks, as Pulseq MATLAB
    axes = ('z', 'y', 'x')  # the order of mr2 rotation matrices
    previous, previous_block = torch.zeros(3, dtype=torch.float64), -1
    for i, block in enumerate(seq.blocks):
        duration = to_float(block.duration)
        grads = [block.gz, block.gy, block.gx]
        if duration <= EPS and all(g is None for g in grads):
            continue  # an empty block, e.g. labels only: interpreters skip it
        corners: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        for grad in grads:
            if grad is None:
                corners.append(None)
                continue
            times, values = grad.corners()
            corners.append((times.detach().cpu().to(torch.float64), values.detach().cpu().to(torch.float64)))
        finite = [points is None or bool(torch.isfinite(torch.cat(points)).all()) for points in corners]
        if not all(finite):
            for k in (k for k, ok in enumerate(finite) if not ok):
                issues.append(Issue(i, f'g{axes[k]}', 'waveform', 'the times or amplitudes are not finite'))
            previous, previous_block = torch.zeros(3, dtype=torch.float64), i
            continue
        rotation = block.rotation
        matrix = None if rotation is None else rotation.as_matrix().detach().cpu().to(torch.float64).reshape(3, 3)
        if matrix is not None and not bool(torch.isfinite(matrix).all()):
            issues.append(Issue(i, 'block', 'rotation', 'the rotation is not finite'))
            previous, previous_block = torch.zeros(3, dtype=torch.float64), i
            continue
        start, end = torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
        for k, points in enumerate(corners):
            if points is None:
                continue
            times, values = points
            if to_float(times[0]) <= EPS:
                start[k] = values[0]
            elif abs(to_float(values[0])) > step:
                message = f'starts at {to_float(values[0]):.6g} Hz/m after the block start, not at 0'
                issues.append(Issue(i, f'g{axes[k]}', 'first', message))
            if to_float(times[-1]) >= duration - EPS:
                end[k] = values[-1]
            elif abs(to_float(values[-1])) > step:
                message = f'ends at {to_float(values[-1]):.6g} Hz/m before the block end, not at 0'
                issues.append(Issue(i, f'g{axes[k]}', 'last', message))
        if matrix is not None:
            start, end = matrix @ start, matrix @ end
        for k in range(3):
            if abs(to_float(start[k] - previous[k])) > jump:
                message = f'jumps from {to_float(previous[k]):.6g} to {to_float(start[k]):.6g} Hz/m at the block start'
                issues.append(Issue(i, 'gradients', axes[k], message))
        previous, previous_block = end, i
        if all(points is None for points in corners):
            continue
        peak, slew = _peak_and_slew(corners, matrix, system)
        for k in range(3):
            if to_float(peak[k]) > system.max_grad * (1 + 1e-6):
                message = f'{to_float(peak[k]):.6g} Hz/m exceeds the maximum gradient {system.max_grad:.6g} Hz/m'
                issues.append(Issue(i, 'gradients', axes[k], message))
            if to_float(slew[k]) > system.max_slew * (1 + 1e-6):
                message = f'{to_float(slew[k]):.6g} Hz/m/s exceeds the maximum slew rate {system.max_slew:.6g} Hz/m/s'
                issues.append(Issue(i, 'gradients', axes[k], message))
    for k in range(3):
        if abs(to_float(previous[k])) > jump:
            message = f'the sequence ends at {to_float(previous[k]):.6g} Hz/m, not at 0'
            issues.append(Issue(previous_block, 'gradients', axes[k], message))
    return issues


def _peak_and_slew(
    corners: list[tuple[torch.Tensor, torch.Tensor] | None], matrix: torch.Tensor | None, system: Opts
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the peak amplitude and slew rate on each physical axis of one block's gradients (z, y, x).

    At a corner time shared by several corners of a gradient (a step or a spike), every value counts for the
    peak, and the slew rate is infinite.
    """
    times = torch.unique(torch.cat([t for points in corners if points is not None for t in points[:1]]))
    times = times[torch.cat([torch.ones(1, dtype=torch.bool), torch.diff(times) > EPS])]
    shape = (3, len(times))
    before, after = torch.zeros(shape, dtype=torch.float64), torch.zeros(shape, dtype=torch.float64)
    for k, points in enumerate(corners):
        if points is None:
            continue
        t, v = points
        between = interp(times, t, v)
        first = torch.searchsorted(t, times - EPS).clamp(max=len(t) - 1)
        last = (torch.searchsorted(t, times + EPS, right=True) - 1).clamp(min=0)
        before[k] = torch.where((t[first] - times).abs() <= EPS, v[first], between)
        after[k] = torch.where((t[last] - times).abs() <= EPS, v[last], between)
    high, low = torch.maximum(before, after), torch.minimum(before, after)  # extremes at each time
    for k, points in enumerate(corners):
        if points is not None:
            t, v = points
            at = torch.searchsorted(times, t - EPS).clamp(max=len(times) - 1)  # the time of each corner
            high[k] = high[k].scatter_reduce(0, at, v, 'amax')
            low[k] = low[k].scatter_reduce(0, at, v, 'amin')
    steps = ((high - low) > 1e-6 * system.max_grad).any(dim=1)
    if matrix is not None:
        before, after, high, low = (matrix @ x for x in (before, after, high, low))
    peak = torch.stack([x.abs() for x in (before, after, high, low)]).amax(dim=(0, 2))
    slopes = (before[:, 1:] - after[:, :-1]).abs() / torch.diff(times)
    slew = slopes.amax(dim=1) if slopes.numel() else torch.zeros(3, dtype=torch.float64)
    if matrix is not None:  # a step on one logical axis is a step on the physical axes it maps to
        steps = ((matrix.abs() > 1e-9).to(torch.float64) @ steps.to(torch.float64)) > 0
    return peak, torch.where(steps, torch.inf, slew)


def _check_siemens(seq: Sequence, system: Opts) -> list[Issue]:
    """Check the rules of the Siemens interpreter, see `check`."""
    issues: list[Issue] = []

    def on_raster(value: float, step: float) -> bool:
        return math.isfinite(value) and abs(value / step - round(value / step)) < _RASTER_TOLERANCE

    def definition(name: str, default: float, valid: Callable[[float], bool], what: str) -> float:
        value = seq.definitions.get(name, default)
        number = value.item() if isinstance(value, torch.Tensor | np.ndarray) and value.ndim == 0 else value
        if isinstance(number, bool) or not (isinstance(number, numbers.Real) and valid(float(number))):
            issues.append(Issue(-1, 'definitions', name, f'{value!r} is not {what}'))
            return default
        return float(number)

    def positive(x: float) -> bool:
        return math.isfinite(x) and x > 0

    def whole(x: float) -> bool:
        return math.isfinite(x) and x >= 0 and x == round(x)

    oversampling = definition('ReadoutOversamplingFactor', 1.0, positive, 'a positive number')
    max_segment = int(definition('MaxAdcSegmentLength', 0, whole, 'a whole number of samples'))
    echo_times = seq.definitions.get('TE')
    if isinstance(echo_times, torch.Tensor | np.ndarray):
        n_echo_times = echo_times.size if isinstance(echo_times, np.ndarray) else echo_times.numel()
    else:
        n_echo_times = len(echo_times) if isinstance(echo_times, list | tuple) else int(echo_times is not None)
    if n_echo_times > 32:
        issues.append(Issue(-1, 'definitions', 'TE', f'{n_echo_times} echo times; the interpreter takes 32'))
    unknown_labels: set[str] = set()
    arbitrary_reported = rotation_reported = False
    for i, block in enumerate(seq.blocks):
        duration = to_float(block.duration)
        own = system.block_duration_raster
        if (own is None or not on_raster(own, _SIEMENS_RASTER)) and not on_raster(duration, _SIEMENS_RASTER):
            message = f'{duration * 1e6:.3f} us is not a multiple of 10 us, the raster of the interpreter'
            issues.append(Issue(i, 'block', 'duration', message))
        if (adc := block.adc) is not None:
            n, dwell = adc.num_samples, to_float(adc.dwell)
            if not on_raster(dwell, 1e-9):
                issues.append(Issue(i, 'adc', 'dwell', f'{dwell * 1e9:.3f} ns is not a whole number of ns'))
            end = _SIEMENS_RASTER + to_float(adc.delay) + n * dwell
            finite = math.isfinite(end) and math.isfinite(duration)  # else reported by check_timing
            if finite and math.ceil(end / _SIEMENS_RASTER - 1e-6) > math.ceil(duration / _SIEMENS_RASTER - 1e-6):
                message = 'the samples plus 10 us, on the 10 us raster, end after the block'
                issues.append(Issue(i, 'adc', 'duration', message))
            if n % 2:
                issues.append(Issue(i, 'adc', 'num_samples', f'{n} samples; the interpreter needs an even number'))
            counts = [c for c in range(1, 129) if n % c == 0 and n // c <= max_segment] if max_segment > 0 else [1]
            if not counts:
                message = f'{n} samples do not split into at most 128 equal segments of {max_segment} samples'
                issues.append(Issue(i, 'adc', 'num_samples', message))
            else:
                segment = n // counts[0]
                if segment > 8192:
                    message = f'segments of {segment} samples, more than 8192; set MaxAdcSegmentLength to at most 8192'
                    issues.append(Issue(i, 'adc', 'num_samples', message))
                if counts[0] > 1 and not on_raster(segment * dwell, _SIEMENS_RASTER):
                    message = f'segments of {segment * dwell * 1e6:.3f} us are not a multiple of 10 us'
                    issues.append(Issue(i, 'adc', 'num_samples', message))
                if counts[0] > 1 and segment % 2:
                    issues.append(Issue(i, 'adc', 'num_samples', f'segments of {segment} samples, an odd number'))
                if abs(segment / oversampling - round(segment / oversampling)) > 1e-9:
                    message = f'{segment} samples per segment, not a multiple of the oversampling {oversampling:g}'
                    issues.append(Issue(i, 'adc', 'num_samples', message))
        if (adc := block.adc) is not None and adc.phase_modulation is not None and bool(adc.phase_modulation.any()):
            message = 'the interpreter applies only the phase offset; the phase modulation is lost'
            issues.append(Issue(i, 'adc', 'phase_modulation', message))
        if block.rotation is not None and not rotation_reported:
            rotation_reported = True
            message = (
                'the interpreter (build 2025-04-11) reads rotation matrices, not quaternions, and keeps a rotation '
                'after its block; rotate the gradients with pp.rotate instead'
            )
            issues.append(Issue(i, 'block', 'rotation', message))
        if len(block.triggers) > 1:
            issues.append(Issue(i, 'trigger', 'block', f'{len(block.triggers)} triggers; the interpreter plays one'))
        for label in block.labels:
            if label.label in _SIEMENS_UNKNOWN_LABELS and label.label not in unknown_labels:
                unknown_labels.add(label.label)
                issues.append(Issue(i, 'label', label.label, f'the interpreter does not know the label {label.label}'))
        # arbitrary gradients on the raster; extended trapezoids (explicit times) have no such rule
        arbitrary = any(isinstance(g, ArbitraryGradient) and g.time is None for g in (block.gx, block.gy, block.gz))
        if arbitrary and not arbitrary_reported and not math.isclose(system.grad_raster_time or 0.0, _SIEMENS_RASTER):
            arbitrary_reported = True
            message = 'arbitrary gradients need a gradient raster of 10 us on the interpreter'
            issues.append(Issue(i, 'gradients', 'raster', message))
        if (soft := block.soft_delay) is not None:
            if not soft.hint or len(soft.hint.encode()) > 31 or any(c.isspace() for c in soft.hint):
                message = f'{soft.hint!r}: the interpreter needs 1 to 31 bytes (UTF-8) without white space'
                issues.append(Issue(i, 'soft_delay', 'hint', message))
            if not on_raster(to_float(soft.offset), 1e-6):
                message = f'{to_float(soft.offset) * 1e6:.3f} us is not a whole number of us'
                issues.append(Issue(i, 'soft_delay', 'offset', message))
            factor = to_float(soft.factor)
            if not math.isfinite(factor) or factor == 0 or factor != round(factor):
                issues.append(Issue(i, 'soft_delay', 'factor', f'{factor:g} is not a nonzero integer'))
    for hint, number in soft_delay_numbers(seq)[0].items():
        if not 0 <= number < 4:
            message = f'soft delay {hint!r} has number {number}; the interpreter supports the numbers 0 to 3'
            issues.append(Issue(-1, 'soft_delay', 'num_id', message))
    return issues


@dataclass(frozen=True, eq=False)
class RFTimes:
    """Centers and carrier of the excitation and refocusing pulses, as ``pypulseq.Sequence.rf_times``.

    Pulses are grouped by `mr1.seq.events.pulse_role`; unlike pypulseq, a pulse of use ``'undefined'``
    above 100° counts as refocusing. The offsets are `(2, pulses)`: frequency [Hz] and phase at the center [rad], with
    ppm offsets if the sequence has a Larmor frequency.
    """

    excitation: torch.Tensor
    excitation_offsets: torch.Tensor
    refocusing: torch.Tensor
    refocusing_offsets: torch.Tensor


def rf_times(seq: Sequence) -> RFTimes:
    """Get the centers and carrier of the excitation and refocusing pulses, see `RFTimes`."""
    timing = Timing(seq)
    start, device = timing.start, timing.device
    rf_entries = [(i, b.rf) for i, b in enumerate(seq.blocks) if b.rf is not None]
    rfs = [rf for _, rf in rf_entries]
    integral = rf_integrals(rfs).detach() if rfs else torch.zeros(0)
    groups: dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {'excitation': [], 'refocusing': []}
    for p, (index, rf) in enumerate(rf_entries):
        kind = pulse_role(rf.use, to_float(2 * math.pi * integral[p].abs()))
        if kind in groups:
            frequency, phase = rf.offsets(seq.larmor_frequency)  # phase at the center, in pypulseq's sense of rotation
            groups[kind].append(
                (start[index] + rf.delay + rf.center, frequency, phase + 2 * math.pi * frequency * rf.center)
            )

    def stack(entries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
        if not entries:
            return torch.zeros(0, dtype=torch.float64, device=device), torch.zeros(
                2, 0, dtype=torch.float64, device=device
            )
        times, frequencies, phases = (torch.stack(x) for x in zip(*entries, strict=True))
        return times, torch.stack((frequencies, phases))

    return RFTimes(*stack(groups['excitation']), *stack(groups['refocusing']))


@dataclass(frozen=True, eq=False)
class ADCTimes:
    """Times of all ADC samples [s] and the receiver offsets of each ADC, as ``pypulseq.Sequence.adc_times``.

    The offsets are `(2, ADCs)`: frequency [Hz] and phase [rad], with ppm offsets if the sequence
    has a Larmor frequency.
    """

    samples: torch.Tensor
    offsets: torch.Tensor


def adc_times(seq: Sequence) -> ADCTimes:
    """Get the times of all ADC samples and the receiver offsets of each ADC, see `ADCTimes`."""
    timing = Timing(seq)
    start, device = timing.start, timing.device
    samples, offsets = [], []
    for index, block in enumerate(seq.blocks):
        if (adc := block.adc) is None:
            continue
        relative = (torch.arange(adc.num_samples, dtype=torch.float64, device=device) + 0.5) * adc.dwell
        samples.append(start[index] + adc.delay + relative)
        offsets.append(torch.stack(adc.offsets(seq.larmor_frequency)))
    if not samples:
        return ADCTimes(
            torch.zeros(0, dtype=torch.float64, device=device),
            torch.zeros(2, 0, dtype=torch.float64, device=device),
        )
    return ADCTimes(torch.cat(samples), torch.stack(offsets, 1))


@dataclass(frozen=True, eq=False)
class KSpace:
    """The k-space trajectory of a sequence [1/m], as ``pypulseq.Sequence.calculate_kspace``, rows (x, y, z)."""

    k_adc: torch.Tensor
    """At the ADC samples, `(3, samples)`."""
    k: torch.Tensor
    """At `t_k`, `(3, times)`."""
    t_excitation: torch.Tensor
    """Centers of the excitation pulses [s]."""
    t_refocusing: torch.Tensor
    """Centers of the refocusing pulses [s]."""
    t_adc: torch.Tensor
    """Times of the ADC samples [s]."""
    t_k: torch.Tensor
    """Gradient corners, block boundaries, pulse centers and ADC samples, in time order [s]."""


def calculate_kspace(
    seq: Sequence,
    trajectory_delay: float | tuple[float, float, float] = 0.0,
    gradient_offset: float | tuple[float, float, float] = 0.0,
) -> KSpace:
    """Calculate the k-space trajectory, like ``pypulseq.Sequence.calculate_kspace``.

    Gradient moments are integrated exactly (block rotations included); excitations reset k
    to the origin and refocusing pulses mirror it.

    Parameters
    ----------
    seq
        The sequence.
    trajectory_delay
        Time [s] by which the gradients are shifted earlier relative to RF and ADC, as pypulseq,
        for all channels or per (x, y, z).
    gradient_offset
        Constant background gradient [Hz/m], for all channels or per (x, y, z).
    """
    timing = Timing(seq)
    start, device = timing.start, timing.device
    rf = rf_times(seq)
    t_adc = adc_times(seq).samples
    corners = [start.detach()]
    for waveforms in timing.waveforms.values():
        corners += [(start[index, None] + times).detach().flatten() for index, times, _ in waveforms.groups]
    t_k = torch.unique(torch.cat([*corners, rf.excitation, rf.refocusing, t_adc, start[-1:] + timing.duration[-1:]]))
    # (x, y, z) to (z, y, x)
    delay = torch.as_tensor(trajectory_delay, dtype=torch.float64, device=device).expand(3).flip(0)
    offset = torch.as_tensor(gradient_offset, dtype=torch.float64, device=device).expand(3).flip(0)
    uniform_delay = bool((delay == delay[0]).all())

    def moment(times: torch.Tensor) -> torch.Tensor:
        """Moments in (z, y, x) up to the times, `(times, 3)`."""
        if uniform_delay:
            shifted = timing.moments(times + delay[0])
        else:
            shifted = torch.stack([timing.moments(times + d)[:, j] for j, d in enumerate(delay)], -1)
        return shifted + offset * times[:, None]

    events = sorted(
        [(to_float(t), 'excitation') for t in rf.excitation] + [(to_float(t), 'refocusing') for t in rf.refocusing]
    )
    queries = torch.cat((t_adc, t_k))
    order = torch.argsort(queries, stable=True)
    sorted_queries = queries[order]
    m_queries = moment(sorted_queries)
    event_times = torch.tensor([t for t, _ in events], dtype=torch.float64, device=device)
    m_events = moment(event_times) if events else torch.zeros(0, 3, dtype=torch.float64, device=device)
    k_sorted = torch.zeros_like(m_queries)
    zero = torch.zeros(3, dtype=torch.float64, device=device)
    k0, m_previous, position = zero, zero, 0
    for (t, kind), m_event in [*zip(events, m_events, strict=True), ((math.inf, 'end'), None)]:
        stop = int(torch.searchsorted(sorted_queries, sorted_queries.new_tensor(t), right=False))
        k_sorted[position:stop] = k0 + m_queries[position:stop] - m_previous
        position = stop
        if m_event is not None:
            k0 = zero if kind == 'excitation' else -(k0 + m_event - m_previous)
            m_previous = m_event
    k_all = torch.empty_like(k_sorted)
    k_all[order] = k_sorted
    k_adc, k = k_all[: len(t_adc)].T.flip(0), k_all[len(t_adc) :].T.flip(0)  # (z, y, x) to (x, y, z)
    return KSpace(k_adc, k, rf.excitation, rf.refocusing, t_adc, t_k)
