"""Timing checks, RF and ADC times and the k-space trajectory of a sequence, like pypulseq's."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mr1.seq.events import EPS, GRADIENT_SLOTS, ArbitraryGradient, TrapezoidGradient, pulse_role, rf_integrals
from mr1.seq.system import Opts
from mr1.seq.timing import Timing

if TYPE_CHECKING:
    from mr1.seq.sequence import Sequence

_RASTER_TOLERANCE = 1e-6  # relative to the raster
"""Relative tolerance of raster checks, as pypulseq's."""


@dataclass(frozen=True)
class TimingIssue:
    """A timing problem of one event in one block."""

    block: int
    """Index of the block (0-based)."""
    event: str
    """``'block'``, ``'rf'``, ``'gx'``, ``'gy'``, ``'gz'``, ``'adc'``, ``'trigger'`` or ``'soft_delay'``."""
    field: str
    """The field, e.g. ``'delay'``."""
    message: str
    """What is wrong."""

    def __str__(self) -> str:
        """Format as ``block 3, rf.delay: message``."""
        return f'block {self.block}, {self.event}.{self.field}: {self.message}'


def effective_system(seq: Sequence) -> Opts:
    """Get ``seq.system``, else the default `Opts` with the rasters of ``seq.definitions``."""
    if seq.system is not None:
        return seq.system
    defaults, definitions = Opts(), seq.definitions
    return Opts(
        grad_raster_time=float(definitions.get('GradientRasterTime', defaults.grad_raster_time)),
        rf_raster_time=float(definitions.get('RadiofrequencyRasterTime', defaults.rf_raster_time)),
        adc_raster_time=float(definitions.get('AdcRasterTime', defaults.adc_raster_time)),
        block_duration_raster=float(definitions.get('BlockDurationRaster', defaults.block_duration_raster)),
    )


def soft_delay_numbers(seq: Sequence) -> tuple[dict[str, int], list[TimingIssue]]:
    """Get the number of each soft delay hint, as a written file has it: their `num_id`, else the lowest free number.

    Returns
    -------
        The number of each hint, and the blocks where a hint has two numbers or a number two hints.
    """
    hint_to_id: dict[str, int] = {}
    id_to_hint: dict[int, str] = {}
    issues: list[TimingIssue] = []
    unnumbered: list[str] = []
    for i, block in enumerate(seq.blocks):
        if (soft := block.soft_delay) is None:
            continue
        if soft.num_id is None:
            unnumbered.append(soft.hint)
            continue
        if hint_to_id.setdefault(soft.hint, soft.num_id) != soft.num_id:
            message = f'soft delay {soft.hint!r} has conflicting num_ids {hint_to_id[soft.hint]} and {soft.num_id}'
            issues.append(TimingIssue(i, 'soft_delay', 'num_id', message))
        if id_to_hint.setdefault(soft.num_id, soft.hint) != soft.hint:
            message = f'soft delay {soft.num_id} has conflicting hints {id_to_hint[soft.num_id]!r} and {soft.hint!r}'
            issues.append(TimingIssue(i, 'soft_delay', 'hint', message))
    free = (n for n in itertools.count() if n not in id_to_hint)
    for hint in dict.fromkeys(unnumbered):
        if hint not in hint_to_id:
            hint_to_id[hint] = next(free)
    return hint_to_id, issues


def check_timing(seq: Sequence) -> list[TimingIssue]:
    """Check rasters, dead times, ringdown times and soft delays, like ``pypulseq.check_timing``.

    The system is ``seq.system``, or rasters from ``seq.definitions``, else the default `Opts`.

    Returns
    -------
        The problems found; none: the timing is valid.
    """
    system = effective_system(seq)
    errors: list[TimingIssue] = []

    def raster(block: int, event: str, field: str, value: float, step: float, name: str) -> None:
        steps = value / step
        if abs(steps - round(steps)) >= _RASTER_TOLERANCE:
            nearest = round(steps) * step
            message = f'{value * 1e6:.3f} us is not on the {name} (nearest {nearest * 1e6:.3f} us)'
            errors.append(TimingIssue(block, event, field, message))

    def nonnegative(block: int, event: str, field: str, value: float) -> None:
        if value < -EPS:
            errors.append(TimingIssue(block, event, field, f'negative {field} {value * 1e6:.3f} us'))

    soft_defaults: dict[str, float] = {}
    for i, block in enumerate(seq.blocks):
        content = float(block.end)
        duration = float(block.duration)
        nonnegative(i, 'block', 'duration', duration)
        raster(i, 'block', 'duration', duration, system.block_duration_raster, 'block duration raster')
        if content > duration + EPS:
            message = f'the events end at {content * 1e6:.3f} us, after the block duration {duration * 1e6:.3f} us'
            errors.append(TimingIssue(i, 'block', 'duration', message))
        if (rf := block.rf) is not None:
            nonnegative(i, 'rf', 'delay', float(rf.delay))
            raster(i, 'rf', 'delay', float(rf.delay), system.rf_raster_time, 'RF raster')
            raster(i, 'rf', 'duration', float(rf.duration), system.rf_raster_time, 'RF raster')
            if float(rf.delay) < system.rf_dead_time - EPS:
                message = f'delay {float(rf.delay) * 1e6:.3f} us < RF dead time {system.rf_dead_time * 1e6:.0f} us'
                errors.append(TimingIssue(i, 'rf', 'delay', message))
            end = float(rf.delay + rf.duration)
            if end + system.rf_ringdown_time > duration + EPS:
                message = (
                    f'the pulse ends at {end * 1e6:.3f} us, less than the RF ringdown time '
                    f'{system.rf_ringdown_time * 1e6:.0f} us before the block end {duration * 1e6:.3f} us'
                )
                errors.append(TimingIssue(i, 'rf', 'duration', message))
        for name in GRADIENT_SLOTS.values():
            grad = getattr(block, name)
            if grad is None:
                continue
            nonnegative(i, name, 'delay', float(grad.delay))
            raster(i, name, 'delay', float(grad.delay), system.grad_raster_time, 'gradient raster')
            if isinstance(grad, TrapezoidGradient):
                for field in ('rise_time', 'flat_time', 'fall_time'):
                    value = float(getattr(grad, field))
                    nonnegative(i, name, field, value)
                    raster(i, name, field, value, system.grad_raster_time, 'gradient raster')
            elif isinstance(grad, ArbitraryGradient):
                raster(i, name, 'duration', float(grad.duration), system.grad_raster_time, 'gradient raster')
                if grad.time is not None:
                    for t in grad.time.detach().tolist():
                        raster(i, name, 'time', float(t), system.grad_raster_time, 'gradient raster')
        if (adc := block.adc) is not None:
            nonnegative(i, 'adc', 'delay', float(adc.delay))
            raster(i, 'adc', 'delay', float(adc.delay), system.rf_raster_time, 'RF raster')
            if float(adc.dwell) <= 0:
                errors.append(TimingIssue(i, 'adc', 'dwell', f'non-positive dwell {float(adc.dwell) * 1e6:.3f} us'))
            else:
                raster(i, 'adc', 'dwell', float(adc.dwell), system.adc_raster_time, 'ADC raster')
            if float(adc.delay) < system.adc_dead_time - EPS:
                message = f'delay {float(adc.delay) * 1e6:.3f} us < ADC dead time {system.adc_dead_time * 1e6:.0f} us'
                errors.append(TimingIssue(i, 'adc', 'delay', message))
            end = float(adc.delay) + adc.num_samples * float(adc.dwell)
            if end + system.adc_dead_time > duration + EPS:
                message = f'the samples end at {end * 1e6:.3f} us, within the ADC dead time of the block end'
                errors.append(TimingIssue(i, 'adc', 'duration', message))
        for trigger in block.triggers:
            nonnegative(i, 'trigger', 'delay', float(trigger.delay))
            nonnegative(i, 'trigger', 'duration', float(trigger.duration))
            raster(i, 'trigger', 'delay', float(trigger.delay), system.grad_raster_time, 'gradient raster')
            raster(i, 'trigger', 'duration', float(trigger.duration), system.grad_raster_time, 'gradient raster')
        if (soft := block.soft_delay) is not None:
            if any(e is not None for e in (block.rf, block.gx, block.gy, block.gz, block.adc)):
                errors.append(TimingIssue(i, 'soft_delay', 'block', 'a soft delay needs a block without events'))
            if block.delay is not None or block.fixed_duration is not None:
                message = 'a soft delay sets the block duration; the block cannot have a delay or fixed duration'
                errors.append(TimingIssue(i, 'soft_delay', 'block', message))
            if duration <= 0:
                errors.append(TimingIssue(i, 'soft_delay', 'duration', 'soft delay duration must be positive'))
            if float(soft.factor) == 0:
                errors.append(TimingIssue(i, 'soft_delay', 'factor', 'the factor is zero'))
            else:
                default = (duration - float(soft.offset)) * float(soft.factor)
                if abs(soft_defaults.setdefault(soft.hint, default) - default) > 1e-7:
                    message = f'soft delay {soft.hint}: the default input differs from that of earlier blocks'
                    errors.append(TimingIssue(i, 'soft_delay', 'duration', message))
    return sorted(errors + soft_delay_numbers(seq)[1], key=lambda issue: issue.block)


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
        kind = pulse_role(rf.use, float(2 * math.pi * integral[p].abs()))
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
        [(float(t), 'excitation') for t in rf.excitation] + [(float(t), 'refocusing') for t in rf.refocusing]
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
