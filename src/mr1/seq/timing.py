"""Timing of block sequences: block starts and durations, and gradient moments at any time.

Differentiable with respect to all event tensors and block durations. Checks only what it relies on: block
durations, and events that end within their block.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mr1.seq.events import EPS, GRADIENT_SLOTS, ZYX, ArbitraryGradient, TrapezoidGradient, trapezoid_corners

if TYPE_CHECKING:
    from mr1.seq.sequence import Block, Sequence

_AXES = tuple(GRADIENT_SLOTS[c] for c in ZYX)


def stack_scalars(values: list, device: torch.device) -> torch.Tensor:
    """Stack scalar tensors (numbers are converted) to one float64 tensor on ``device``."""
    if all(isinstance(v, torch.Tensor) and v.device == device for v in values):
        return torch.stack(values).to(dtype=torch.float64)
    return torch.stack([torch.as_tensor(v, dtype=torch.float64, device=device) for v in values])


def _cumulative(
    t0: torch.Tensor, t1: torch.Tensor, a0: torch.Tensor, a1: torch.Tensor, query: torch.Tensor
) -> torch.Tensor:
    """Integrate linear pieces from (t0, a0) to (t1, a1), sorted and non-overlapping, up to ``query`` times.

    The branches are chosen with detached masks and the time offset is not clamped, so that queries
    exactly on a corner keep their derivative with respect to all times.
    """
    if not len(t0):
        return torch.zeros_like(query)
    span = t1 - t0
    area = (a0 + a1) / 2 * span
    before = torch.cumsum(area, 0) - area  # integral up to the start of each piece
    piece = (torch.searchsorted(t0.detach().contiguous(), query.detach().contiguous(), right=True) - 1).clamp(min=0)
    t0, span, a0, a1, area, before = (x[piece] for x in (t0, span, a0, a1, area, before))
    dt = query - t0
    started = (dt >= 0).detach()
    inside = started & (dt <= span).detach()
    slope = torch.where(span > 0, (a1 - a0) / span.clamp(min=1e-30), 0.0)
    partial = before + a0 * dt + 0.5 * slope * dt**2
    return torch.where(inside, partial, torch.where(started, before + area, torch.zeros_like(partial)))


def _steps(time: torch.Tensor, value: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Sum ``value`` over the steps with ``time <= query``."""
    if not len(time):
        return torch.zeros_like(query)
    order = torch.argsort(time.detach())
    cumulative = torch.cat((value.new_zeros(1), torch.cumsum(value[order], 0)))
    return cumulative[torch.searchsorted(time.detach()[order].contiguous(), query.detach().contiguous(), right=True)]


class _Waveforms:
    """Gradient corners of one axis relative to their block start, grouped as `(count, corners)` arrays."""

    def __init__(self, blocks: list[Block], axis: str, device: torch.device) -> None:
        self.groups: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []  # block index, times, values
        trapezoids = [(i, g) for i, b in enumerate(blocks) if isinstance(g := getattr(b, axis), TrapezoidGradient)]
        if trapezoids:
            params = [
                stack_scalars([getattr(g, name) for _, g in trapezoids], device)
                for name in ('delay', 'rise_time', 'flat_time', 'fall_time', 'amplitude')
            ]
            times, values = trapezoid_corners(*params)
            self.groups.append((torch.tensor([i for i, _ in trapezoids], device=device), times, values))
        arbitrary: dict[int, tuple[list[int], ArbitraryGradient]] = {}
        for i, b in enumerate(blocks):
            g = getattr(b, axis)
            if isinstance(g, ArbitraryGradient):
                arbitrary.setdefault(id(g), ([], g))[0].append(i)
        for indices, g in arbitrary.values():
            times, values = g.corners()
            idx = torch.tensor(indices, device=device)
            self.groups.append(
                (
                    idx,
                    times.to(device, torch.float64)[None].expand(len(indices), -1),
                    values.to(device, torch.float64)[None].expand(len(indices), -1),
                )
            )

    def ends(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Get block index and end time (relative to the block start) of every gradient."""
        if not self.groups:
            return None
        return torch.cat([index for index, _, _ in self.groups]), torch.cat([t[:, -1] for _, t, _ in self.groups])

    def moment(self, start: torch.Tensor, query: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        """Get the gradient moment accumulated up to ``query`` times; ``weight`` scales the gradients of each block.

        Gradients cannot overlap: each block has one per axis, and events end within their block.
        """
        if not self.groups:
            return torch.zeros_like(query)
        absolute = [
            (start[index, None] + times, values if weight is None else values * weight[index, None])
            for index, times, values in self.groups
        ]
        t0 = torch.cat([t[:, :-1].reshape(-1) for t, _ in absolute])
        t1 = torch.cat([t[:, 1:].reshape(-1) for t, _ in absolute])
        a0 = torch.cat([a[:, :-1].reshape(-1) for _, a in absolute])
        a1 = torch.cat([a[:, 1:].reshape(-1) for _, a in absolute])
        # Zero-length pieces carry no area, only its derivative with respect to their duration. They are summed
        # as steps, so that rounding at block boundaries cannot break the order of the other pieces.
        empty = (t1 <= t0).detach()
        order = torch.argsort(t0[~empty].detach(), stable=True)
        step_time, step_area = t0[empty], (a0[empty] + a1[empty]) / 2 * (t1[empty] - t0[empty])
        t0, t1, a0, a1 = (x[~empty][order] for x in (t0, t1, a0, a1))
        return _cumulative(t0, t1, a0, a1, query) + _steps(step_time, step_area, query)


def _block_durations(
    blocks: list[Block], ends: list[tuple[str, torch.Tensor, torch.Tensor]], device: torch.device
) -> torch.Tensor:
    """Get the fixed block durations, or the end of the last event; raise if an event ends after its block."""
    fixed = [b.fixed_duration for b in blocks]
    has_fixed = torch.tensor([d is not None for d in fixed], device=device)
    zero = torch.zeros((), dtype=torch.float64, device=device)
    duration = stack_scalars([d if d is not None else zero for d in fixed], device)
    derived = torch.zeros(len(blocks), dtype=torch.float64, device=device)
    if ends:
        index = torch.cat([i for _, i, _ in ends])
        end = torch.cat([e for _, _, e in ends])
        derived = derived.scatter_reduce(0, index, end, reduce='amax', include_self=True)
    duration = torch.where(has_fixed, duration, derived)
    bad = (~(torch.isfinite(duration.detach()) & (duration.detach() >= 0))).nonzero()
    if len(bad):
        raise ValueError(f'Block {int(bad[0, 0])} needs a finite, nonnegative duration')
    for name, block_index, event_end in ends:
        late = (event_end.detach() > duration.detach()[block_index] + EPS).nonzero()
        if len(late):
            raise ValueError(f'The {name} of block {int(block_index[late[0, 0]])} ends after the block')
    return duration


class Timing:
    """Events, block starts and durations and gradient waveforms of a sequence; each distinct RF object once."""

    def __init__(self, seq: Sequence) -> None:
        blocks = seq.blocks
        first_event = next((e for b in blocks for e in b.events()), None)
        first_tensor = next(iter(first_event.tensors()))[1] if first_event is not None else None
        if first_tensor is None:
            first_tensor = next((b.fixed_duration for b in blocks if b.fixed_duration is not None), None)
        self.device = device = first_tensor.device if first_tensor is not None else torch.device('cpu')

        rfs = [(i, b.rf) for i, b in enumerate(blocks) if b.rf is not None]
        self.rf_blocks = [i for i, _ in rfs]
        self.rfs = [rf for _, rf in rfs]
        self.rf_index = torch.tensor(self.rf_blocks, device=device, dtype=torch.long)
        distinct = {id(rf): rf for rf in self.rfs}  # in order of first use
        position = {key: k for k, key in enumerate(distinct)}
        self.rf_occurrence = torch.tensor([position[id(rf)] for rf in self.rfs], device=device, dtype=torch.long)
        self.unique_rfs = unique = list(distinct.values())
        ends: list[tuple[str, torch.Tensor, torch.Tensor]] = []
        if unique:
            rf_end = stack_scalars([rf.end for rf in unique], device)
            ends.append(('RF pulse', self.rf_index, rf_end[self.rf_occurrence]))

        adcs = [(i, b.adc) for i, b in enumerate(blocks) if b.adc is not None]
        self.adc_blocks = [i for i, _ in adcs]
        self.adcs = [adc for _, adc in adcs]
        self.adc_index = torch.tensor(self.adc_blocks, device=device, dtype=torch.long)
        if self.adcs:
            ends.append(('ADC', self.adc_index, stack_scalars([a.end for a in self.adcs], device)))

        triggers = [(i, t) for i, b in enumerate(blocks) for t in b.triggers]
        if triggers:
            index = torch.tensor([i for i, _ in triggers], device=device)
            ends.append(('trigger', index, stack_scalars([t.end for _, t in triggers], device)))
        for i, b in enumerate(blocks):
            others = (b.rf, b.gx, b.gy, b.gz, b.adc, b.delay, b.fixed_duration)
            if b.soft_delay is not None and any(other is not None for other in others):
                raise ValueError(
                    f'Block {i} has a soft delay, which sets the block duration, together with events, a delay '
                    'or a fixed duration'
                )
        for name, slot in (('delay', 'delay'), ('soft delay', 'soft_delay')):
            present = [(i, getattr(b, slot)) for i, b in enumerate(blocks) if getattr(b, slot) is not None]
            if present:
                index = torch.tensor([i for i, _ in present], device=device)
                ends.append((name, index, stack_scalars([e.end for _, e in present], device)))

        self.waveforms = {axis: _Waveforms(blocks, axis, device) for axis in _AXES}
        rotated = [(i, b.rotation) for i, b in enumerate(blocks) if b.rotation is not None]
        self.rotations: torch.Tensor | None = None  # (blocks, 3, 3) in (z, y, x) order, or None
        if rotated:
            matrices = torch.eye(3, dtype=torch.float64, device=device).repeat(len(blocks), 1, 1)
            stacked = torch.stack([r.as_matrix().to(device, torch.float64) for _, r in rotated])
            self.rotations = matrices.index_put((torch.tensor([i for i, _ in rotated], device=device),), stacked)

        for axis, waveforms in self.waveforms.items():
            if (axis_ends := waveforms.ends()) is not None:
                ends.append((f'{axis} gradient', *axis_ends))
        self.duration = _block_durations(blocks, ends, device) if blocks else torch.zeros(0, dtype=torch.float64)
        self.start = torch.cumsum(self.duration, 0) - self.duration

    def moments(self, query: torch.Tensor) -> torch.Tensor:
        """Get the gradient moments up to ``query`` times in (z, y, x) order, with the block rotations applied."""
        if self.rotations is None:
            return torch.stack([self.waveforms[axis].moment(self.start, query) for axis in _AXES], -1)
        active = [(k, axis) for k, axis in enumerate(_AXES) if self.waveforms[axis].groups]
        if not active:
            return query.new_zeros((*query.shape, 3))
        moments = [
            torch.stack(
                [self.waveforms[axis].moment(self.start, query, self.rotations[:, j, k]) for k, axis in active]
            ).sum(0)
            for j in range(3)
        ]
        return torch.stack(moments, -1)
