"""Lowering of block sequences to the event sequence the PDG engine simulates.

RF pulses become rotations at their centers, every ADC sample ends an event,
and gradient moments are integrated exactly. Each pulse also keeps its shape on
the RF raster with the gradient moments during it, for finite-duration pulses.
Differentiable with respect to all event
tensors and block durations; only the order of events is fixed. Lowering checks
only what it relies on: block durations, and events that end within their block.

Sense of rotation: Pulseq describes RF and ADC for spins that precess as
``exp(+2πi f t)``: a pulse is ``signal · exp(i (phase_offset + 2π f t))`` and the
receiver demodulates with ``exp(-i (phase_offset + 2π f t))``, ``t`` from the start
of the RF shape or of the ADC. Raw scanner data follow this sense. The engine
simulates the mirror image, spins that precess as ``exp(-2πi (f t + k·r))``, and so
returns the conjugate: k-space as `mr2.data.KData` holds it (mr2 conjugates
scanner data when it reads them). Lowering therefore conjugates all RF and ADC
phases: this module is the only place where the two senses meet.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from typing_extensions import Self

from mr1._func import differentiated, unwrapped
from mr1._warn import warn
from mr1.seq.events import ADC, EPS, RF, ArbitraryGradient, PulseRole, pulse_role
from mr1.seq.layout import label_values
from mr1.seq.timing import Timing, stack_scalars

if TYPE_CHECKING:
    from mr2.data import Rotation

    from mr1.seq.sequence import Block, Sequence


@dataclass(frozen=True, eq=False)
class PulseShapes:
    """Distinct finite-duration RF pulse shapes as cells, indexed by repetition.

    Each repetition plays one stored shape ``index[r]`` rotated by the constant RF phase ``phase[r]`` [rad].
    Without ``index`` or ``phase``, every repetition has its own shape in order with zero phase offset.
    """

    rotation: torch.Tensor
    """Complex rotation of each RF cell of each distinct shape, ``2π · signal · dt`` with frequency
    modulation [rad], `(cells,)`."""
    steps: torch.Tensor
    """Gradient moment [cycles/m] in (z, y, x) order and duration [s] of each RF cell, `(cells, 4)`."""
    counts: tuple[int, ...]
    """Number of RF cells of each distinct shape."""
    halves: torch.Tensor
    """Gradient moment and duration from pulse start to center and center to end, `(repetitions, 2, 4)`.
    The events already contain them, so the pulse rotation is taken relative to them."""
    index: tuple[int, ...] = ()
    """Stored shape played by each repetition, `(repetitions,)`. Empty: ``(0, 1, ..., len(counts) - 1)``."""
    phase: torch.Tensor | None = None
    """Constant RF phase offset of each repetition relative to its shape [rad], `(repetitions,)`. None: zero."""

    def __post_init__(self) -> None:
        """Check shapes."""
        if any(c <= 0 for c in self.counts):
            raise ValueError('counts must be positive')
        n_shapes, cells = len(self.counts), sum(self.counts)
        if not self.index:
            object.__setattr__(self, 'index', tuple(range(n_shapes)))
        reps = len(self.index)
        if any(not 0 <= i < n_shapes for i in self.index):
            raise ValueError('index must refer to stored shapes')
        if self.rotation.shape != (cells,):
            raise ValueError('rotation needs shape (cells,), matching counts')
        if self.steps.shape != (cells, 4):
            raise ValueError('steps needs shape (cells, 4)')
        if self.halves.shape != (reps, 2, 4):
            raise ValueError('halves needs shape (repetitions, 2, 4)')
        if self.phase is not None and self.phase.shape != (reps,):
            raise ValueError('phase needs shape (repetitions,)')

    def __len__(self) -> int:
        """Return the number of repetitions."""
        return len(self.index)

    def repetition_rotation(self, repetition: int) -> torch.Tensor:
        """Get the complex cell rotations of one repetition, with its constant RF phase applied."""
        shape = self.index[repetition]
        start = sum(self.counts[:shape])
        rot = self.rotation[start : start + self.counts[shape]]
        if self.phase is None:
            return rot
        return rot * torch.polar(torch.ones((), dtype=self.phase.dtype, device=rot.device), self.phase[repetition])

    def to(self, device: torch.device | str | None = None) -> Self:
        """Move all tensors to ``device``."""
        return dataclasses.replace(
            self,
            rotation=self.rotation.to(device),
            steps=self.steps.to(device),
            halves=self.halves.to(device),
            phase=None if self.phase is None else self.phase.to(device),
        )


# A stdlib dataclass: per-repetition and per-event fields do not broadcast like the fields of `mr2.data.Dataclass`.
@dataclass(frozen=True, eq=False)
class EventSequence:
    """A sequence lowered to repetitions of an instantaneous pulse followed by events.

    Built by `mr1.pdg.lower`; users describe sequences with
    blocks. Per-repetition tensors have length ``len(event_counts)``,
    per-event tensors ``sum(event_counts)``. The ADC samples at the end of an
    event; the gradient moment of an event accumulates during it. All
    floating-point tensors may require gradients. The event layout
    (``event_counts`` and ``adc``) is fixed by a compiled execution plan.
    """

    angle: torch.Tensor
    """Flip angle of each pulse [rad], `(repetitions,)`."""
    phase: torch.Tensor
    """Phase of each pulse [rad], `(repetitions,)`."""
    event_time: torch.Tensor
    """Duration of each event [s], `(events,)`."""
    gradm: torch.Tensor
    """Gradient moment of each event [cycles/m], `(events, 3)` in (z, y, x) order."""
    adc: torch.Tensor
    """ADC sample at the end of each event, bool `(events,)`."""
    adc_phase: torch.Tensor
    """Receiver phase of each event [rad], `(events,)`."""
    event_counts: tuple[int, ...]
    """Number of events of each repetition."""
    roles: tuple[PulseRole, ...] = ()
    """Role of each pulse in the nominal k-space trajectory. Empty: every pulse excites."""
    acquisitions: tuple[int, ...] = ()
    """ADC samples of each acquisition (readout line), in time order, as lowering finds them."""
    labels: Mapping[str, torch.Tensor] = field(default_factory=dict)
    """Labels of each acquisition (names of `mr2.data.AcqIdx`, e.g. ``k1``, ``slice``), `(acquisitions,)`."""
    acq_info: Mapping[str, torch.Tensor] = field(default_factory=dict)
    """Further fields of `mr2.data.AcqInfo` of each acquisition, `(acquisitions,)`, without gradients:
    ``acquisition_time_stamp``, the start of the ADC from the start of the sequence [s], and ``sample_time_us``,
    the dwell time [µs]. Sample ``n`` of an acquisition is taken ``(n + 0.5)`` dwell times after its start."""
    pulses: PulseShapes | None = None
    """Finite-duration RF pulse shapes for ``pulses='shaped'``. None: instantaneous only."""

    def __post_init__(self) -> None:
        """Check shapes."""
        if not self.event_counts or any(c <= 0 for c in self.event_counts):
            raise ValueError('event_counts must be nonempty and positive')
        reps, events = len(self.event_counts), sum(self.event_counts)
        if self.angle.shape != (reps,) or self.phase.shape != (reps,):
            raise ValueError('angle and phase need shape (repetitions,)')
        if self.event_time.shape != (events,) or self.adc.shape != (events,) or self.adc_phase.shape != (events,):
            raise ValueError('event_time, adc and adc_phase need shape (events,)')
        if self.gradm.shape != (events, 3):
            raise ValueError('gradm needs shape (events, 3)')
        if self.roles and len(self.roles) != reps:
            raise ValueError('roles needs one entry per repetition')
        if self.acquisitions and self.adc.device.type == 'cpu' and sum(self.acquisitions) != int(self.adc.sum()):
            raise ValueError('acquisitions must add up to the number of ADC samples')
        if any(value.shape != (len(self.acquisitions),) for value in (*self.labels.values(), *self.acq_info.values())):
            raise ValueError('labels and acq_info need shape (acquisitions,)')
        if self.pulses is not None and len(self.pulses) != reps:
            raise ValueError('pulses needs one entry per repetition')

    def __len__(self) -> int:
        """Return the number of repetitions."""
        return len(self.event_counts)

    @property
    def device(self) -> torch.device:
        """Device of the sequence tensors."""
        return self.event_time.device

    def to(self, device: torch.device | str | None = None) -> Self:
        """Move all tensors to ``device``; labels and acquisition information stay on the CPU."""
        changes: dict[str, Any] = {
            f.name: value.to(device)
            for f in dataclasses.fields(self)
            if isinstance(value := getattr(self, f.name), torch.Tensor)
        }
        if self.pulses is not None:
            changes['pulses'] = self.pulses.to(device)
        return dataclasses.replace(self, **changes)

    def kspace(self) -> torch.Tensor:
        """Nominal trajectory (k [cycles/m], dephasing time [s]) at the end of every event, `(events, 4)`.

        Excitation pulses reset to the origin, refocusing pulses mirror the position, others leave it.
        """
        position = self.gradm.new_zeros(4)
        steps = torch.cat((self.gradm, self.event_time[:, None]), dim=1).split(self.event_counts)
        result = []
        for r, step in enumerate(steps):
            role = self.roles[r] if self.roles else 'excitation'
            if role == 'refocusing':
                position = -position
            elif role == 'excitation':
                position = torch.zeros_like(position)
            trajectory = position + step.cumsum(0)
            if len(trajectory):
                position = trajectory[-1]
            result.append(trajectory)
        return torch.cat(result)


def _wrap(phase: torch.Tensor) -> torch.Tensor:
    """Wrap phases [rad] to [-π, π), keeping their precision when a later cast narrows them."""
    return torch.remainder(phase + math.pi, 2 * math.pi) - math.pi


_GridKey = tuple[str, int, int]


class _KeyTable:
    """Intern constant tensors by value within one lowering call; differentiated tensors keep unique object IDs."""

    def __init__(self) -> None:
        self._next = 0
        self._by_id: dict[int, tuple[torch.Tensor, int]] = {}
        self._by_value: dict[Any, int] = {}
        self._rotations: dict[int, tuple[Rotation, int]] = {}

    def _alloc(self) -> int:
        key = self._next
        self._next += 1
        return key

    def tensor(self, tensor: torch.Tensor) -> int:
        """Get a compact integer key for ``tensor``."""
        tid = id(tensor)
        if (cached := self._by_id.get(tid)) is not None:
            return cached[1]
        if differentiated(tensor):
            key = self._alloc()
        else:
            plain = unwrapped(tensor).detach()
            value: Any = plain.item() if plain.ndim == 0 else (plain.shape, tuple(plain.reshape(-1).tolist()))
            if (key := self._by_value.get(value)) is None:
                key = self._alloc()
                self._by_value[value] = key
        self._by_id[tid] = (tensor, key)
        return key

    def rotation(self, rot: Rotation | None) -> int | None:
        """Get a compact integer key for a block rotation (including improper inversions)."""
        if rot is None:
            return None
        rid = id(rot)
        if (cached := self._rotations.get(rid)) is not None:
            return cached[1]
        key = self.tensor(rot.as_matrix())
        self._rotations[rid] = (rot, key)
        return key


def _rf_grid_key(rf: RF, keys: _KeyTable) -> _GridKey:
    """Key of the RF sample grid (edges relative to delay)."""
    if rf.explicit:
        assert rf.time is not None
        return ('explicit', keys.tensor(rf.time), keys.tensor(rf.dwell))
    return ('dwell', keys.tensor(rf.dwell), len(rf.signal))


def _block_grad_key(block: Block, keys: _KeyTable) -> tuple[Any, ...] | None:
    """Key of all gradients played during a block, including its rotation; None if no gradients."""
    grads = tuple(
        None
        if g is None
        else (
            type(g),
            g.oversampled if isinstance(g, ArbitraryGradient) else None,
            tuple((name, keys.tensor(t)) for name, t in g.tensors()),
        )
        for g in (block.gz, block.gy, block.gx)
    )
    return None if grads == (None, None, None) else (*grads, keys.rotation(block.rotation))


@dataclass(frozen=True)
class _RFShape:
    """Rasterized base RF shape before per-repetition constant phase and gradient steps."""

    rotation: torch.Tensor
    edges: torch.Tensor
    integral: torch.Tensor
    bounds: tuple[int, ...]
    segment_totals: tuple[torch.Tensor, ...]


def _rasterize_rfs(
    rfs: list[RF],
    grid_keys: list[_GridKey],
    larmor: float | None,
    max_segment: float | None,
    device: torch.device,
) -> list[_RFShape]:
    """Rasterize distinct base RF pulses grouped by their sample grid, in the engine's sense of rotation.

    ``rotation`` includes the frequency ramp ``2π f t`` without the constant phase offset (applied per repetition).
    ``integral`` is the complex integral ``∫ signal dt`` without carrier modulation, keeping zero-width explicit steps.
    """
    groups: dict[_GridKey, list[tuple[int, RF]]] = {}
    for idx, (rf, gkey) in enumerate(zip(rfs, grid_keys, strict=True)):
        groups.setdefault(gkey, []).append((idx, rf))
    shapes: dict[int, _RFShape] = {}
    for gkey, members in groups.items():
        signal = torch.stack([rf.signal.to(device, torch.complex128) for _, rf in members])
        rf0 = members[0][1]
        if gkey[0] == 'explicit':
            assert rf0.time is not None
            dwell = float(unwrapped(rf0.dwell).detach())
            steps = unwrapped(rf0.time).detach().diff().tolist()
            cells = tuple(max(1, round(step / dwell)) if step > 0 else 0 for step in steps)
            if not any(cells):  # all samples at one time: one cell of zero length
                cells = (1, *cells[1:])
            time = rf0.time.to(device, torch.float64)
            piece = torch.repeat_interleave(torch.arange(len(cells), device=device), torch.tensor(cells, device=device))
            count = torch.tensor(cells, dtype=torch.float64, device=device)[piece]
            first = torch.cat([torch.arange(m, dtype=torch.float64, device=device) for m in cells if m])
            lo, hi = first / count, (first + 1) / count  # the cell within its piece, as fractions
            start, step = time[piece], time.diff()[piece]
            edges = torch.cat((start + lo * step, time[-1:]))
            midpoints = start + (lo + hi) / 2 * step
            s0, s1 = signal[:, piece], signal[:, piece + 1]
            area = step * (hi - lo) * (s0 + (s1 - s0) * (lo + hi) / 2)
            integrals = (time.diff() * (signal[:, :-1] + signal[:, 1:]) / 2).sum(-1)
        else:
            dwell = rf0.dwell.to(device, torch.float64)
            edges = torch.arange(signal.shape[1] + 1, dtype=torch.float64, device=device) * dwell
            midpoints = (edges[:-1] + edges[1:]) / 2
            area = dwell * signal
            integrals = area.sum(-1)
        frequency = torch.stack([rf.offsets(larmor)[0].to(device, torch.float64) for _, rf in members])[:, None]
        carrier = 2 * math.pi * frequency * midpoints
        # polar, not exp of a complex tensor: complex128 exp fails on some CUDA drivers.
        rotation = 2 * math.pi * (area * torch.polar(torch.ones_like(carrier), carrier)).conj()
        n_cells = len(edges) - 1
        segs = (
            1
            if max_segment is None
            else min(n_cells, max(1, math.ceil(float(unwrapped(edges[-1] - edges[0]).detach()) / max_segment - EPS)))
        )
        bounds = tuple(round(i * n_cells / segs) for i in range(segs + 1))
        for row, (idx, _) in enumerate(members):
            rot = rotation[row]
            seg_totals = () if segs == 1 else tuple(rot[lo:hi].sum() for lo, hi in itertools.pairwise(bounds))
            shapes[idx] = _RFShape(rot, edges, integrals[row], bounds, seg_totals)
    return [shapes[i] for i in range(len(rfs))]


@dataclass(frozen=True)
class _ShapeSpec:
    """One distinct stored pulse shape (or segment) and where its cell gradient moments come from."""

    rotation: torch.Tensor
    dt: torch.Tensor
    query_index: int | None
    lo: int
    hi: int


def _unique_pulse_shapes(
    timing: Timing,
    base_shapes: list[_RFShape],
    rf_base: list[int],
    base_grid_keys: list[_GridKey],
    offsets: torch.Tensor,
    delays_host: list[float],
    keys: _KeyTable,
) -> tuple[tuple[_ShapeSpec, ...], tuple[torch.Tensor, ...], list[int]]:
    """Deduplicate stored pulse shapes and their cell-edge gradient queries across repetitions."""
    # Any differentiated timing, gradient, or rotation means boundary-touching edges may differentiate across blocks.
    boundary_diff = (
        differentiated(timing.start, timing.duration)
        or (timing.rotations is not None and differentiated(timing.rotations))
        or any(differentiated(t, v) for w in timing.waveforms.values() for _, t, v in w.groups)
    )
    block_durs = unwrapped(timing.duration[timing.rf_index]).detach().tolist()
    base_span = [(float(unwrapped(s.edges[0]).detach()), float(unwrapped(s.edges[-1]).detach())) for s in base_shapes]

    grad_query_index: dict[Any, int] = {}
    grad_queries: list[torch.Tensor] = []
    shape_start: dict[tuple[int, Any], int] = {}
    specs: list[_ShapeSpec] = []
    pulse_shape_start: list[int] = []

    for p, (block, rf) in enumerate(zip(timing.rf_blocks, timing.rfs, strict=True)):
        b_idx = rf_base[p]
        shape = base_shapes[b_idx]
        e0, e1 = base_span[b_idx]
        start_local, end_local = delays_host[p] + e0, delays_host[p] + e1
        strict = boundary_diff or differentiated(rf.delay, shape.edges)
        in_block = (
            start_local > EPS and end_local < block_durs[p] - EPS
            if strict
            else start_local >= 0.0 and end_local <= block_durs[p] + EPS
        )
        grad_key = _block_grad_key(timing.blocks[block], keys)
        if in_block and grad_key is None:
            gkey: Any = None
            gq_idx: int | None = None
        else:
            gkey = (base_grid_keys[b_idx], keys.tensor(rf.delay), grad_key) if in_block else ('block', block, p)
            if (gq_idx := grad_query_index.get(gkey)) is None:
                gq_idx = len(grad_queries)
                grad_query_index[gkey] = gq_idx
                grad_queries.append(offsets[p] + shape.edges)

        skey = (b_idx, gkey)
        if (start_idx := shape_start.get(skey)) is None:
            start_idx = len(specs)
            shape_start[skey] = start_idx
            for lo, hi in itertools.pairwise(shape.bounds):
                specs.append(_ShapeSpec(shape.rotation[lo:hi], shape.edges[lo : hi + 1].diff(), gq_idx, lo, hi))
        pulse_shape_start.append(start_idx)

    return tuple(specs), tuple(grad_queries), pulse_shape_start


def _expand_splits(
    plan: _PulsePlan, base_shapes: list[_RFShape], rf_base: list[int], offsets: torch.Tensor
) -> _PulsePlan:
    """Expand split pulses into segment repetitions while reusing whole-pulse values for unsplit pulses."""
    centers, first_edges, last_edges = [], [], []
    angles, phases, shape_phases = [], [], []
    out_roles: list[PulseRole] = []
    out_index: list[int] = []
    for p, b_idx in enumerate(rf_base):
        shape = base_shapes[b_idx]
        start_idx = plan.shape_index[p]
        if not shape.segment_totals:
            centers.append(plan.center[p])
            first_edges.append(plan.first_edge[p])
            last_edges.append(plan.last_edge[p])
            angles.append(plan.angle[p])
            phases.append(plan.phase[p])
            shape_phases.append(plan.shape_phase[p])
            out_roles.append(plan.roles[p])
            out_index.append(start_idx)
            continue
        cell_edges = offsets[p] + shape.edges
        pulse_center = float(unwrapped(plan.center[p]).detach())
        segs = len(shape.segment_totals)
        # Exactly one segment receives the pulse role, even when pulse_center sits on the last edge.
        center_seg = min(
            segs - 1,
            sum(
                float(unwrapped(cell_edges[hi]).detach()) <= pulse_center for _, hi in itertools.pairwise(shape.bounds)
            ),
        )
        for seg, ((lo, hi), total) in enumerate(
            zip(itertools.pairwise(shape.bounds), shape.segment_totals, strict=True)
        ):
            centers.append((cell_edges[lo] + cell_edges[hi]) / 2)
            first_edges.append(cell_edges[lo])
            last_edges.append(cell_edges[hi])
            angles.append(total.abs())
            phases.append(total.angle() + plan.shape_phase[p])
            shape_phases.append(plan.shape_phase[p])
            out_roles.append(plan.roles[p] if seg == center_seg else 'none')
            out_index.append(start_idx + seg)
    return dataclasses.replace(
        plan,
        center=torch.stack(centers),
        first_edge=torch.stack(first_edges),
        last_edge=torch.stack(last_edges),
        angle=torch.stack(angles),
        phase=torch.stack(phases),
        shape_phase=torch.stack(shape_phases),
        roles=tuple(out_roles),
        shape_index=tuple(out_index),
    )


@dataclass(frozen=True)
class _PulsePlan:
    """Prepared per-repetition pulse metadata and distinct shape specs for one `Timing.moments` call."""

    center: torch.Tensor
    angle: torch.Tensor
    phase: torch.Tensor
    roles: tuple[PulseRole, ...]
    first_edge: torch.Tensor
    last_edge: torch.Tensor
    shape_index: tuple[int, ...]
    shape_phase: torch.Tensor
    shapes: tuple[_ShapeSpec, ...]
    grad_queries: tuple[torch.Tensor, ...]

    def finish(
        self, timing: Timing, event_times: torch.Tensor | None = None
    ) -> tuple[PulseShapes, torch.Tensor | None]:
        """Evaluate pulse and optional event moments in one `Timing.moments` call and build `PulseShapes`."""
        pulse_edges = torch.cat(self.grad_queries) if self.grad_queries else self.center.new_zeros(0)
        parts = [pulse_edges, self.first_edge, self.center, self.last_edge]
        if event_times is not None:
            parts.append(event_times)
        moments = timing.moments(torch.cat(parts)).split([len(p) for p in parts])
        edge_moments, m_first, m_center, m_last = moments[:4]
        event_moments = moments[4] if event_times is not None else None

        query_steps = (
            [m.diff(dim=0) for m in edge_moments.split([len(q) for q in self.grad_queries])]
            if self.grad_queries
            else []
        )
        steps = torch.cat(
            [
                torch.cat(
                    (
                        s.dt.new_zeros((s.hi - s.lo, 3))
                        if s.query_index is None
                        else query_steps[s.query_index][s.lo : s.hi],
                        s.dt[:, None],
                    ),
                    dim=1,
                )
                for s in self.shapes
            ]
        )
        halves = torch.stack(
            (
                torch.cat((m_center - m_first, (self.center - self.first_edge)[:, None]), dim=1),
                torch.cat((m_last - m_center, (self.last_edge - self.center)[:, None]), dim=1),
            ),
            dim=1,
        )
        pulse_shapes = PulseShapes(
            rotation=torch.cat([s.rotation for s in self.shapes]),
            steps=steps,
            counts=tuple(len(s.rotation) for s in self.shapes),
            halves=halves,
            index=self.shape_index,
            phase=self.shape_phase,
        )
        return pulse_shapes, event_moments


def _plan_pulses(timing: Timing, larmor: float | None, max_segment: float | None) -> _PulsePlan:
    """Prepare deduplicated RF shapes, gradient queries, and per-repetition pulse metadata."""
    device = timing.device
    keys = _KeyTable()
    base_index: dict[tuple[Any, ...], int] = {}
    base_rfs: list[RF] = []
    base_grid_keys: list[_GridKey] = []
    rf_base: list[int] = []
    for rf in timing.rfs:
        grid_key = _rf_grid_key(rf, keys)
        bkey = (
            keys.tensor(rf.signal),
            grid_key,
            keys.tensor(rf.freq_offset),
            None if larmor is None else keys.tensor(rf.freq_ppm),
        )
        if (b_idx := base_index.get(bkey)) is None:
            b_idx = len(base_rfs)
            base_index[bkey] = b_idx
            base_rfs.append(rf)
            base_grid_keys.append(grid_key)
        rf_base.append(b_idx)

    base_shapes = _rasterize_rfs(base_rfs, base_grid_keys, larmor, max_segment, device)
    delays = stack_scalars([rf.delay for rf in timing.rfs], device)
    offsets = timing.start[timing.rf_index] + delays
    rf_centers = stack_scalars([rf.center for rf in timing.rfs], device)
    freq_phase = [rf.offsets(larmor) for rf in timing.rfs]
    rf_freqs = stack_scalars([f for f, _ in freq_phase], device)
    rf_phases = stack_scalars([p for _, p in freq_phase], device)

    shapes, grad_queries, pulse_shape_start = _unique_pulse_shapes(
        timing, base_shapes, rf_base, base_grid_keys, offsets, unwrapped(delays).detach().tolist(), keys
    )

    rep_base = torch.tensor(rf_base, dtype=torch.long, device=device)
    base_edge0 = torch.stack([s.edges[0] for s in base_shapes])
    base_edge1 = torch.stack([s.edges[-1] for s in base_shapes])
    base_integral = torch.stack([s.integral for s in base_shapes])
    base_angle = 2 * math.pi * base_integral.abs()
    base_int_angle = base_integral.angle()
    angle_host = unwrapped(base_angle).detach().tolist() if any(rf.use == 'undefined' for rf in timing.rfs) else None
    roles = tuple(
        pulse_role(rf.use, 0.0 if angle_host is None or rf.use != 'undefined' else angle_host[b])
        for rf, b in zip(timing.rfs, rf_base, strict=True)
    )

    plan = _PulsePlan(
        center=offsets + rf_centers,
        angle=base_angle[rep_base],
        phase=-(rf_phases + 2 * math.pi * rf_freqs * rf_centers) - base_int_angle[rep_base],
        roles=roles,
        first_edge=offsets + base_edge0[rep_base],
        last_edge=offsets + base_edge1[rep_base],
        shape_index=tuple(pulse_shape_start),
        shape_phase=-rf_phases,
        shapes=shapes,
        grad_queries=grad_queries,
    )
    return _expand_splits(plan, base_shapes, rf_base, offsets) if any(s.segment_totals for s in base_shapes) else plan


def pulses(
    timing: Timing, larmor: float | None = None, max_segment: float | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[PulseRole, ...], PulseShapes]:
    """Get the pulse of every repetition, splitting pulses longer than ``max_segment`` into segments.

    Returns ``(center, angle, phase, roles, shapes)`` where ``shapes`` is a `PulseShapes` holding
    each distinct RF shape indexed by repetition. A segment is centered on its midpoint; the segment holding
    the original pulse center keeps the pulse's role, the others get ``'none'``.
    """
    plan = _plan_pulses(timing, larmor, max_segment)
    shapes, _ = plan.finish(timing)
    return plan.center, plan.angle, plan.phase, plan.roles, shapes


def adc_samples(timing: Timing, larmor: float | None = None) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Get the time and receiver phase of every ADC sample, and the number of samples of each ADC."""
    adcs, device = timing.adcs, timing.device
    counts = np.array([adc.num_samples for adc in adcs], dtype=np.int64)
    if not adcs:
        return timing.start.new_zeros(0), timing.start.new_zeros(0), counts
    which = torch.as_tensor(np.repeat(np.arange(len(adcs)), counts), device=device)
    sample = torch.as_tensor(np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts), device=device)
    carriers = [adc.offsets(larmor) for adc in adcs]
    dwell = stack_scalars([a.dwell for a in adcs], device)[which]
    delay = stack_scalars([a.delay for a in adcs], device)[which]
    frequency = stack_scalars([c[0] for c in carriers], device)[which]
    modulation = [
        torch.zeros(a.num_samples, dtype=torch.float64, device=device)
        if a.phase_modulation is None
        else a.phase_modulation.to(device, torch.float64)
        for a in adcs
    ]
    phase_offset = stack_scalars([c[1] for c in carriers], device)[which] + torch.cat(modulation)
    since_start = (sample.double() + 0.5) * dwell  # Pulseq counts the carrier phase from the start of the ADC
    time = timing.start[timing.adc_index[which]] + delay + since_start
    # Conjugate of Pulseq's demodulation; with π/2, a pulse about x gives a real, positive signal.
    return time, math.pi / 2 + phase_offset + 2 * math.pi * frequency * since_start, counts


def lower(seq: Sequence, max_segment: float | None = None) -> EventSequence:
    """Lower a block sequence to the event sequence the PDG engine simulates, see the module documentation.

    Parameters
    ----------
    seq
        The sequence.
    max_segment
        Split pulses longer than this [s] into segments of whole RF raster cells, each a repetition of its
        own: relaxation, gradients and off-resonance then also act between the segments of a pulse. None
        keeps every pulse whole.

    Returns
    -------
        The event sequence.
    """
    if not seq.blocks:
        raise ValueError('The sequence has no blocks')
    timing = Timing(seq)
    if not timing.rfs:
        raise ValueError('The sequence has no RF pulse')
    device, larmor = timing.device, seq.larmor_frequency
    if larmor is None:
        events: list[RF | ADC] = [*timing.unique_rfs, *{id(a): a for a in timing.adcs}.values()]
        ppm = stack_scalars([v for e in events for v in (e.freq_ppm, e.phase_ppm)], device)
        if bool((ppm.detach() != 0).any()):
            warn('ppm offsets are ignored: the sequence has no Larmor frequency')
    start = timing.start
    plan = _plan_pulses(timing, larmor, max_segment)
    center = plan.center
    adc_time, adc_phase, counts = adc_samples(timing, larmor)

    # Acquisitions that start at or before the first pulse center are dropped.
    # Values are read with `tolist`: inside `torch.func` transforms, tensors have no storage for `Tensor.numpy`.
    first_sample = np.asarray(adc_time.detach()[torch.as_tensor(np.cumsum(counts) - counts, device=device)].tolist())
    kept = first_sample > float(center.detach().min()) + EPS  # samples are in time order (dwell > 0)
    if not kept.all():
        warn(f'{int((~kept).sum())} ADC block(s) at or before the first RF pulse are dropped')
        keep = torch.as_tensor(np.repeat(kept, counts), device=device)
        adc_time, adc_phase = adc_time[keep], adc_phase[keep]
    kept_blocks = [b for b, k in zip(timing.adc_blocks, kept, strict=True) if k]

    # Boundaries in time order; an ADC sample at the same time as a pulse belongs to the earlier repetition.
    # The end of the sequence comes last: validation keeps events within their blocks, so a later event
    # can only be rounding (e.g. a pulse center computed differently from the block end).
    inner = torch.cat((adc_time, center))
    end = start[-1:] + timing.duration[-1:]
    latest = inner.max()[None]
    end = torch.where(latest.detach() > end.detach(), latest, end)
    kind = np.concatenate((np.zeros(len(adc_time)), np.ones(len(center)), [2]))
    points = torch.cat((inner, end))
    order = np.lexsort((kind, [*inner.detach().tolist(), np.inf]))
    order = order[np.argmax(kind[order] == 1) :]  # start at the first pulse
    kind = kind[order]
    times = points[torch.as_tensor(order, device=device)]
    # Event k runs from point k to point k + 1; points of kind 1 start repetitions.
    ends_adc = kind[1:] == 0
    event_counts = tuple(int(c) for c in np.bincount(np.cumsum(kind[:-1] == 1) - 1, minlength=len(center)))
    # One `timing.moments` call evaluates both the unique pulse cell edges/halves and the event moments.
    pulse_shapes, event_moments = plan.finish(timing, times)
    assert event_moments is not None
    gradm = event_moments.diff(dim=0)
    ends_adc_t = torch.as_tensor(ends_adc, device=device)
    event_phase = times.new_zeros(len(kind) - 1)
    event_phase[ends_adc_t] = adc_phase[torch.as_tensor(order[1:][ends_adc], device=device)]

    labels = label_values(seq.blocks, kept_blocks)
    acq_info = {}
    if kept_blocks:
        kept_adcs = [adc for adc, k in zip(timing.adcs, kept, strict=True) if k]
        kept_index = torch.as_tensor(kept_blocks, dtype=torch.long, device=device)
        adc_start = start[kept_index] + stack_scalars([a.delay for a in kept_adcs], device)
        acq_info = {
            'acquisition_time_stamp': adc_start.detach().cpu(),
            'sample_time_us': stack_scalars([a.dwell for a in kept_adcs], device).detach().cpu() * 1e6,
        }
    return EventSequence(
        angle=plan.angle,
        phase=_wrap(plan.phase),
        event_time=times.diff(),
        gradm=gradm,
        adc=ends_adc_t,
        adc_phase=_wrap(event_phase),
        event_counts=event_counts,
        roles=plan.roles,
        acquisitions=tuple(int(c) for c, k in zip(counts, kept, strict=True) if k),
        labels=labels,
        acq_info=acq_info,
        pulses=pulse_shapes,
    )
