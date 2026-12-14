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
of the RF shape or of the ADC; the phase of an RF shim weight adds to the pulse phase.
Raw scanner data follow this sense. The engine
simulates the mirror image, spins that precess as ``exp(-2πi (f t + k·r))``, and so
returns the conjugate: k-space as `mr2.data.KData` holds it (mr2 conjugates
scanner data when it reads them). Lowering therefore conjugates all RF and ADC
phases and RF shim weights: this module is the only place where the two senses meet.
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

from mr1._func import differentiated, is_wrapped
from mr1._warn import warn
from mr1.seq.events import ADC, EPS, RF, ArbitraryGradient, Gradient, PulseRole, RFShim, pulse_role
from mr1.seq.layout import label_values
from mr1.seq.timing import Timing, stack_scalars

if TYPE_CHECKING:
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
    rf_shims: torch.Tensor | None = None
    """Distinct transmit weights of the pulses, complex `(shims, channels)`, in the engine's sense of rotation (the
    conjugate of Pulseq's weights); a pulse without an RF shim has weight 1 on every channel. None: no RF shims."""
    rf_shim_index: tuple[int, ...] = ()
    """Row of `rf_shims` of each pulse, one per repetition; empty without RF shims."""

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
        if self.rf_shims is None:
            if self.rf_shim_index:
                raise ValueError('rf_shim_index needs rf_shims')
        elif self.rf_shims.ndim != 2 or self.rf_shims.shape[1] == 0 or len(self.rf_shim_index) != reps:
            raise ValueError('rf_shims needs shape (shims, channels) and rf_shim_index one entry per repetition')
        elif not all(0 <= i < len(self.rf_shims) for i in self.rf_shim_index):
            raise ValueError('rf_shim_index must index rows of rf_shims')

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


class _KeyTable:
    """Intern tensor values to small integer IDs within one lowering call; differentiated tensors keep object id."""

    def __init__(self) -> None:
        self._by_id: dict[int, int] = {}
        self._by_value: dict[Any, int] = {}

    def tensor(self, tensor: torch.Tensor) -> int:
        """Get a compact integer key for ``tensor``."""
        tid = id(tensor)
        if tid in self._by_id:
            return self._by_id[tid]
        if differentiated(tensor) or is_wrapped(tensor):
            key = -(len(self._by_id) + 1)
        else:
            value: Any = (
                (tensor.dtype, tensor.item())
                if tensor.ndim == 0
                else (tensor.dtype, tensor.shape, tuple(tensor.detach().reshape(-1).tolist()))
            )
            key = self._by_value.setdefault(value, len(self._by_value))
        self._by_id[tid] = key
        return key


def _rf_grid_key(rf: RF, keys: _KeyTable) -> Any:
    """Key of the RF sample grid (edges relative to delay)."""
    if rf.explicit:
        assert rf.time is not None
        return ('explicit', keys.tensor(rf.time), keys.tensor(rf.dwell))
    return ('dwell', keys.tensor(rf.dwell), len(rf.signal))


def _rf_base_key(rf: RF, larmor: float | None, keys: _KeyTable) -> Any:
    """Key of an RF pulse's base cell rotations (everything except constant phase, center, delay and use)."""
    return (
        keys.tensor(rf.signal),
        _rf_grid_key(rf, keys),
        keys.tensor(rf.freq_offset),
        None if larmor is None else keys.tensor(rf.freq_ppm),
    )


def _grad_key(grad: Gradient | None, keys: _KeyTable) -> Any:
    """Key of a block gradient event from all of its fields."""
    if grad is None:
        return None
    extra = grad.oversampled if isinstance(grad, ArbitraryGradient) else None
    return (type(grad), extra, tuple((name, keys.tensor(t)) for name, t in grad.tensors()))


def _block_grad_key(block: Block, keys: _KeyTable) -> Any:
    """Key of all gradients played during a block, including its rotation."""
    grads = (_grad_key(block.gz, keys), _grad_key(block.gy, keys), _grad_key(block.gx, keys))
    if grads == (None, None, None):
        return None
    rot = block.rotation
    if rot is None:
        rot_key: Any = None
    else:
        quat = rot.as_quat()
        rot_key = ('rot', id(rot)) if differentiated(quat) or is_wrapped(quat) else keys.tensor(quat)
    return (*grads, rot_key)


def _touches_differentiated_next(timing: Timing, block: int, end_local: float, block_dur: float) -> bool:
    """Whether an RF ending at the block boundary touches a differentiated gradient in the next block."""
    if block + 1 >= len(timing.blocks) or end_local < block_dur - EPS:
        return False
    nxt = timing.blocks[block + 1]
    for grad in (nxt.gz, nxt.gy, nxt.gx):
        if grad is not None and any(differentiated(t) or is_wrapped(t) for _, t in grad.tensors()):
            return True
    return False


def _rf_shapes(
    rfs: list[RF], larmor: float | None, device: torch.device
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Get ``(base_rotation, cell_edges, integral)`` of each distinct base pulse, in the engine's sense of rotation.

    ``base_rotation`` includes the frequency ramp ``2π f t`` from the start of the shape, without the
    constant phase offset ``phase_offset + phase_ppm * 1e-6 * larmor`` (which is applied per repetition).
    ``integral`` is the complex integral ``∫ signal dt`` without carrier modulation.
    """
    groups: dict[tuple, list[tuple[int, RF]]] = {}
    for idx, rf in enumerate(rfs):
        if rf.explicit:
            assert rf.time is not None
            dwell = float(rf.dwell.detach())
            steps = rf.time.detach().diff().tolist()
            cells = tuple(max(1, round(step / dwell)) if step > 0 else 0 for step in steps)
            if not any(cells):  # all samples at one time: one cell of zero length
                cells = (1, *cells[1:])
            grid = ('times', id(rf.time)) if differentiated(rf.time) or is_wrapped(rf.time) else tuple(rf.time.tolist())
            key: tuple = ('explicit', cells, grid)
        else:
            dwell_key = (
                ('dwell', id(rf.dwell))
                if differentiated(rf.dwell) or is_wrapped(rf.dwell)
                else float(rf.dwell.detach())
            )
            key = ('dwell', dwell_key, len(rf.signal))
        groups.setdefault(key, []).append((idx, rf))
    result: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * len(rfs)
    for key, members in groups.items():
        signal = torch.stack([rf.signal.to(device, torch.complex128) for _, rf in members])
        if key[0] == 'explicit':
            cells = key[1]
            time = members[0][1].time.to(device, torch.float64)  # ty: ignore[missing-union-attribute]
            piece = torch.repeat_interleave(torch.arange(len(cells), device=device), torch.tensor(cells, device=device))
            count = torch.tensor(cells, dtype=torch.float64, device=device)[piece]
            first = torch.cat([torch.arange(m, dtype=torch.float64, device=device) for m in cells if m])
            lo, hi = first / count, (first + 1) / count  # the cell within its piece, as fractions
            start, step = time[piece], time.diff()[piece]
            edges = torch.cat((start + lo * step, time[-1:]))
            midpoints = start + (lo + hi) / 2 * step
            s0, s1 = signal[:, piece], signal[:, piece + 1]
            area = step * (hi - lo) * (s0 + (s1 - s0) * (lo + hi) / 2)
        else:
            dwell = members[0][1].dwell.to(device, torch.float64)
            n = signal.shape[1]
            edges = torch.arange(n + 1, dtype=torch.float64, device=device) * dwell
            midpoints = (edges[:-1] + edges[1:]) / 2
            area = dwell * signal
        frequency = torch.stack([rf.offsets(larmor)[0].to(device, torch.float64) for _, rf in members])[:, None]
        carrier = 2 * math.pi * frequency * midpoints
        # polar, not exp of a complex tensor: complex128 exp fails on some CUDA drivers.
        rotation = 2 * math.pi * (area * torch.polar(torch.ones_like(carrier), carrier)).conj()
        integrals = area.sum(-1)
        for row, (idx, _) in enumerate(members):
            result[idx] = (rotation[row], edges, integrals[row])
    return [entry for entry in result if entry is not None]


@dataclass(frozen=True)
class _PreparedPulses:
    """Pulses prepared for a single `Timing.moments` query."""

    center: torch.Tensor
    angle: torch.Tensor
    phase: torch.Tensor
    roles: tuple[PulseRole, ...]
    first_edge: torch.Tensor
    last_edge: torch.Tensor
    shape_rotations: torch.Tensor
    shape_counts: tuple[int, ...]
    shape_index: tuple[int, ...]
    shape_phase: torch.Tensor
    grad_queries: list[torch.Tensor]
    grad_query_counts: list[int]
    source: tuple[int, ...]
    shape_grad_sources: list[tuple[int | None, int, int, torch.Tensor]]


def _prepare_pulses(timing: Timing, larmor: float | None, max_segment: float | None) -> _PreparedPulses:
    """Deduplicate RF shapes and their cell-edge gradient queries before calling `Timing.moments`."""
    device = timing.device
    keys = _KeyTable()
    base_index: dict[Any, int] = {}
    base_rfs: list[RF] = []
    base_edges_keys: list[Any] = []
    rf_base: list[int] = []
    for rf in timing.rfs:
        bkey = _rf_base_key(rf, larmor, keys)
        if bkey not in base_index:
            base_index[bkey] = len(base_rfs)
            base_rfs.append(rf)
            base_edges_keys.append(_rf_grid_key(rf, keys))
        rf_base.append(base_index[bkey])

    base_shapes = _rf_shapes(base_rfs, larmor, device)
    base_edge0 = torch.stack([edges[0] for _, edges, _ in base_shapes])
    base_edge1 = torch.stack([edges[-1] for _, edges, _ in base_shapes])
    base_integral = torch.stack([integral for _, _, integral in base_shapes])
    base_angle = 2 * math.pi * base_integral.abs()
    base_int_angle = base_integral.angle()
    base_edge0_host = [None if is_wrapped(edges) else float(edges[0].detach()) for _, edges, _ in base_shapes]
    base_edge1_host = [None if is_wrapped(edges) else float(edges[-1].detach()) for _, edges, _ in base_shapes]
    base_segments = [
        1
        if max_segment is None
        else min(
            len(rot),
            max(1, math.ceil(float((edges[-1] - edges[0]).detach()) / max_segment - EPS)),
        )
        for rot, edges, _ in base_shapes
    ]
    base_bounds = [
        [round(i * len(rot) / segs) for i in range(segs + 1)]
        for (rot, _, _), segs in zip(base_shapes, base_segments, strict=True)
    ]

    delays = stack_scalars([rf.delay for rf in timing.rfs], device)
    offsets = timing.start[timing.rf_index] + delays
    rf_centers = stack_scalars([rf.center for rf in timing.rfs], device)
    freq_phase = [rf.offsets(larmor) for rf in timing.rfs]
    rf_freqs = stack_scalars([f for f, _ in freq_phase], device)
    rf_phases = stack_scalars([p for _, p in freq_phase], device)
    block_durs_host = None if is_wrapped(timing.duration) else timing.duration[timing.rf_index].detach().tolist()
    delays_host = None if is_wrapped(delays) else delays.detach().tolist()

    grad_query_index: dict[Any, int] = {}
    grad_queries: list[torch.Tensor] = []
    grad_query_counts: list[int] = []
    shape_group_start: dict[tuple[int, Any], int] = {}
    stored_rotations: list[torch.Tensor] = []
    stored_counts: list[int] = []
    stored_grad_sources: list[tuple[int | None, int, int, torch.Tensor]] = []
    pulse_skeys: list[tuple[int, Any]] = []

    for p, (block, rf) in enumerate(zip(timing.rf_blocks, timing.rfs, strict=True)):
        b_idx = rf_base[p]
        base_rot, shape_edges, _ = base_shapes[b_idx]
        e0, e1 = base_edge0_host[b_idx], base_edge1_host[b_idx]
        if block_durs_host is not None and delays_host is not None and e0 is not None and e1 is not None:
            start_local, end_local = delays_host[p] + e0, delays_host[p] + e1
            in_block = (
                start_local >= -EPS
                and end_local <= block_durs_host[p] + EPS
                and not _touches_differentiated_next(timing, block, end_local, block_durs_host[p])
            )
        else:
            in_block = False
        grad_key = _block_grad_key(timing.blocks[block], keys)
        if in_block and grad_key is None:
            gkey: Any = None
            gq_idx: int | None = None
        else:
            gkey = (base_edges_keys[b_idx], keys.tensor(rf.delay), grad_key) if in_block else ('block', block, p)
            if gkey not in grad_query_index:
                grad_query_index[gkey] = len(grad_queries)
                grad_queries.append(offsets[p] + shape_edges)
                grad_query_counts.append(len(base_rot))
            gq_idx = grad_query_index[gkey]

        skey = (b_idx, gkey)
        pulse_skeys.append(skey)
        if skey not in shape_group_start:
            shape_group_start[skey] = len(stored_counts)
            for lo, hi in itertools.pairwise(base_bounds[b_idx]):
                stored_rotations.append(base_rot[lo:hi])
                stored_counts.append(hi - lo)
                stored_grad_sources.append((gq_idx, lo, hi, shape_edges[lo : hi + 1].diff()))

    if all(segs == 1 for segs in base_segments):
        rep_base = torch.tensor(rf_base, dtype=torch.long, device=device)
        center = offsets + rf_centers
        first_edge = offsets + base_edge0[rep_base]
        last_edge = offsets + base_edge1[rep_base]
        angle = base_angle[rep_base]
        phase = -(rf_phases + 2 * math.pi * rf_freqs * rf_centers) - base_int_angle[rep_base]
        shape_phase = -rf_phases
        base_angle_host = None if is_wrapped(base_angle) else base_angle.detach().tolist()
        roles = tuple(
            pulse_role(
                rf.use,
                0.0
                if rf.use != 'undefined'
                else float(base_angle_host[b] if base_angle_host is not None else base_angle[b].detach()),
            )
            for rf, b in zip(timing.rfs, rf_base, strict=True)
        )
        shape_index = tuple(shape_group_start[skey] for skey in pulse_skeys)
    else:
        centers_list, angles_list, phases_list, shape_phases_list = [], [], [], []
        first_edges_list, last_edges_list = [], []
        roles_list: list[PulseRole] = []
        shape_index_list: list[int] = []
        for p, rf in enumerate(timing.rfs):
            b_idx = rf_base[p]
            base_rot, shape_edges, _ = base_shapes[b_idx]
            segs = base_segments[b_idx]
            bounds = base_bounds[b_idx]
            start_idx = shape_group_start[pulse_skeys[p]]
            role = pulse_role(rf.use, 0.0 if rf.use != 'undefined' else float(base_angle[b_idx].detach()))
            if segs == 1:
                centers_list.append(offsets[p] + rf_centers[p])
                first_edges_list.append(offsets[p] + shape_edges[0])
                last_edges_list.append(offsets[p] + shape_edges[-1])
                angles_list.append(base_angle[b_idx])
                phases_list.append(-(rf_phases[p] + 2 * math.pi * rf_freqs[p] * rf_centers[p]) - base_int_angle[b_idx])
                shape_phases_list.append(-rf_phases[p])
                roles_list.append(role)
                shape_index_list.append(start_idx)
                continue
            cell_edges = offsets[p] + shape_edges
            pulse_center = float((offsets[p] + rf_centers[p]).detach())
            # Exactly one segment receives the pulse role, even when pulse_center sits on the last edge.
            center_segment = min(
                segs - 1,
                max(0, sum(float(cell_edges[hi].detach()) <= pulse_center for _, hi in itertools.pairwise(bounds))),
            )
            for seg, (lo, hi) in enumerate(itertools.pairwise(bounds)):
                total = base_rot[lo:hi].sum()
                centers_list.append((cell_edges[lo] + cell_edges[hi]) / 2)
                first_edges_list.append(cell_edges[lo])
                last_edges_list.append(cell_edges[hi])
                angles_list.append(total.abs())
                phases_list.append(total.angle() - rf_phases[p])
                shape_phases_list.append(-rf_phases[p])
                roles_list.append(role if seg == center_segment else 'none')
                shape_index_list.append(start_idx + seg)
        center = torch.stack(centers_list)
        first_edge = torch.stack(first_edges_list)
        last_edge = torch.stack(last_edges_list)
        angle = torch.stack(angles_list)
        phase = torch.stack(phases_list)
        shape_phase = torch.stack(shape_phases_list)
        roles = tuple(roles_list)
        shape_index = tuple(shape_index_list)

    return _PreparedPulses(
        center=center,
        angle=angle,
        phase=phase,
        roles=roles,
        first_edge=first_edge,
        last_edge=last_edge,
        shape_rotations=torch.cat(stored_rotations),
        shape_counts=tuple(stored_counts),
        shape_index=shape_index,
        shape_phase=shape_phase,
        grad_queries=grad_queries,
        grad_query_counts=grad_query_counts,
        source=tuple(p for p, b in enumerate(rf_base) for _ in range(base_segments[b])),
        shape_grad_sources=stored_grad_sources,
    )


def _finish_pulses(
    prepared: _PreparedPulses,
    edge_moments: torch.Tensor,
    m_first: torch.Tensor,
    m_center: torch.Tensor,
    m_last: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[PulseRole, ...], PulseShapes]:
    """Assemble `PulseShapes` from prepared pulse metadata and evaluated gradient moments."""
    grad_step_moments = (
        [m.diff(dim=0) for m in edge_moments.split([c + 1 for c in prepared.grad_query_counts])]
        if prepared.grad_query_counts
        else []
    )
    stored_steps = []
    for gq_idx, lo, hi, dt in prepared.shape_grad_sources:
        grad_step = dt.new_zeros((hi - lo, 3)) if gq_idx is None else grad_step_moments[gq_idx][lo:hi]
        stored_steps.append(torch.cat((grad_step, dt[:, None]), 1))
    steps = torch.cat(stored_steps)
    halves = torch.stack(
        (
            torch.cat((m_center - m_first, (prepared.center - prepared.first_edge)[:, None]), 1),
            torch.cat((m_last - m_center, (prepared.last_edge - prepared.center)[:, None]), 1),
        ),
        dim=1,
    )
    return (
        prepared.center,
        prepared.angle,
        prepared.phase,
        prepared.roles,
        PulseShapes(
            prepared.shape_rotations,
            steps,
            prepared.shape_counts,
            halves,
            prepared.shape_index,
            prepared.shape_phase,
        ),
    )


def pulses(
    timing: Timing, larmor: float | None = None, max_segment: float | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[PulseRole, ...], PulseShapes]:
    """Get the pulse of every repetition, splitting pulses longer than ``max_segment`` into segments.

    Returns ``(center, angle, phase, roles, shapes)`` where ``shapes`` is a `PulseShapes` holding
    each distinct RF shape indexed by repetition. A segment is centered on its midpoint; the segment holding
    the original pulse center keeps the pulse's role, the others get ``'none'``.
    """
    prepared = _prepare_pulses(timing, larmor, max_segment)
    n_reps = len(prepared.center)
    edges = torch.cat(prepared.grad_queries) if prepared.grad_queries else prepared.center.new_zeros(0)
    query = torch.cat((edges, prepared.first_edge, prepared.center, prepared.last_edge))
    edge_moments, m_first, m_center, m_last = timing.moments(query).split((len(edges), n_reps, n_reps, n_reps))
    return _finish_pulses(prepared, edge_moments, m_first, m_center, m_last)


def rf_shims(shims: list[RFShim | None], device: torch.device) -> tuple[torch.Tensor | None, tuple[int, ...]]:
    """Get the distinct transmit weights in the engine's sense of rotation and the row of each pulse.

    Weights that require gradients are distinct per tensor, others per value; a pulse without a shim gets weights
    of 1. Returns None and an empty index without shims.
    """
    if all(shim is None for shim in shims):
        return None, ()
    channels = sorted({shim.channels for shim in shims if shim is not None})
    if len(channels) > 1:
        raise ValueError(f'The RF shims of a sequence need the same number of channels, got {channels}')
    by_object: dict[int, Any] = {}
    rows: dict[Any, torch.Tensor] = {}
    position: dict[Any, int] = {}
    index = []
    for shim in shims:
        if shim is None:
            key: Any = (1 + 0j,) * channels[0]  # as a shim of 1 on every channel
            weights = torch.ones(channels[0], dtype=torch.complex128, device=device)
        else:
            weights = shim.weights
            if id(weights) not in by_object:
                by_object[id(weights)] = (
                    id(weights) if differentiated(weights) or is_wrapped(weights) else tuple(weights.detach().tolist())
                )
            key = by_object[id(weights)]
        if key not in rows:
            position[key] = len(rows)
            rows[key] = weights
        index.append(position[key])
    table = torch.stack([w.to(device, torch.complex128) for w in rows.values()])
    return table.conj().resolve_conj(), tuple(index)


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
    prepared = _prepare_pulses(timing, larmor, max_segment)
    center = prepared.center
    shims, pulse_shim = rf_shims([seq.blocks[block].rf_shim for block in timing.rf_blocks], device)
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
    n_reps = len(center)
    pulse_edges = torch.cat(prepared.grad_queries) if prepared.grad_queries else center.new_zeros(0)
    all_moments = timing.moments(torch.cat((pulse_edges, prepared.first_edge, center, prepared.last_edge, times)))
    edge_moments, m_first, m_center, m_last, event_moments = all_moments.split(
        (len(pulse_edges), n_reps, n_reps, n_reps, len(times))
    )
    _, angle, phase, roles, pulse_shapes = _finish_pulses(prepared, edge_moments, m_first, m_center, m_last)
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
        angle=angle,
        phase=_wrap(phase),
        event_time=times.diff(),
        gradm=gradm,
        adc=ends_adc_t,
        adc_phase=_wrap(event_phase),
        event_counts=event_counts,
        roles=roles,
        acquisitions=tuple(int(c) for c, k in zip(counts, kept, strict=True) if k),
        labels=labels,
        acq_info=acq_info,
        pulses=pulse_shapes,
        rf_shims=shims,
        rf_shim_index=tuple(pulse_shim[p] for p in prepared.source) if shims is not None else (),
    )
