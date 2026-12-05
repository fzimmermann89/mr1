"""State inspection of the PDG engine: the magnetization at checkpoints, reconstructed from the states.

The engine does not simulate magnetization vectors but configuration states: transverse states ``F`` and
longitudinal states ``Z`` (``Z`` stands for ``Mz / 2``). A state is a pathway: its position ``k`` in k-space and
its dephasing time ``τ`` are what the gradients and the free precession since its creation add up to, the same
in every voxel. Its value, the amplitude, differs between voxels (relaxation, the pulses as the voxel sees them)
but holds no position or off-resonance: those enter through the encoding of the state in a voxel at ``r``

    ``encoding = dephasing(k) · exp(-|τ| R2') · exp(-2πi (τ B0 + k · r))``

(`mr1.pdg.data.Voxels.dephasing` for the intra-voxel dephasing). The magnetization of a voxel, in the
engine's sense of rotation, is ``Mxy = Σ_F F · encoding`` and ``Mz = Σ_Z 2 Re(Z · encoding)``.

Only this sum is physical: ``Mx``, ``My`` and ``Mz`` are what a Bloch simulation of the voxel would show, and
what `mr1.inspection.Inspector` returns for every backend. ``k``, ``τ`` and the amplitudes are the engine's
decomposition of it, for debugging the engine and the sequence (which echo pathway carries the signal, which
was pruned); they are not quantities of a single isochromat.

`PDGInspector` reruns the loop over repetitions for the selected voxels only, keeps the states of every
layer, relaxes those of a checkpoint's layer to the checkpoint and sums them. It returns the physical
magnetization (`mr1.inspection.Magnetization`, in the sense of the sequence) and, per checkpoint, the
pathways (`Pathways`): ``k``, ``τ``, the value of every state and its contribution to the magnetization.

The magnetization is exact only for the states the plan simulates. A pruned plan (`mr1.pdg.Pruning`) keeps
the states that matter for the signal: dropped states, e.g. longitudinal ones that are never read again, are
missing from the reconstruction. Use ``Pruning.none()`` (short sequences) to inspect all of the magnetization.
Not supported: voxel motion.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence as SequenceType
from dataclasses import dataclass

import torch

from mr1.inspection import Checkpoint, Magnetization
from mr1.pdg import loop, lowering
from mr1.pdg.data import Voxels
from mr1.pdg.execute import loop_inputs, moments, relaxation
from mr1.pdg.graph import ExecutionPlan
from mr1.pdg.lowering import EventSequence, lower
from mr1.pdg.pulses import PulseModel
from mr1.seq.sequence import Sequence
from mr1.seq.timing import Timing

TIME_TOLERANCE = 1e-12
"""Times [s] closer than this are the same, e.g. a checkpoint at the edge of an RF shape."""


@dataclass(frozen=True, eq=False)
class Pathways:
    """The states of the plan at a checkpoint: those created by the last pulse before it.

    ``contribution`` is in the sense of the sequence, like `mr1.inspection.Magnetization`:
    ``Mx + i My = Σ contribution[transverse]`` and ``Mz = Σ 2 Re(contribution[~transverse])``.
    """

    state: torch.Tensor
    """Index of every state in the plan, `(states,)`."""
    transverse: torch.Tensor
    """Whether a state is transverse (F) or longitudinal (Z), bool `(states,)`."""
    measured: torch.Tensor
    """Whether the readout reads a state (a transverse state at the ADC samples of its repetition), bool `(states,)`."""
    k: torch.Tensor
    """Position of every state in k-space (z, y, x) at the checkpoint [cycles/m], float64 `(states, 3)`."""
    tau: torch.Tensor
    """Dephasing time τ of every state at the checkpoint [s], float64 `(states,)`."""
    amplitude: torch.Tensor
    """Value of every state in every voxel at the checkpoint, relaxed, in the engine's sense: F is a component
    of ``Mxy``, Z of ``Mz / 2``, both relative to ``m0``, before the encoding. Complex `(states, voxels)`."""
    contribution: torch.Tensor
    """What every state adds to the magnetization of every voxel, complex `(states, voxels)`, see above."""


@dataclass(frozen=True, eq=False)
class PDGMagnetization(Magnetization):
    """The magnetization at checkpoints with the states of the PDG engine that make it up."""

    pulse: torch.Tensor
    """The last pulse before every checkpoint, whose states it holds; -1 before the first. `(checkpoints,)`."""
    pathways: tuple[Pathways, ...]
    """The states at every checkpoint."""

    def pathways_at(self, name: str) -> Pathways:
        """Get the states at the checkpoint ``name``."""
        return self.pathways[self.index(name)]


@dataclass(frozen=True)
class Point:
    """A checkpoint resolved on the event sequence: an offset into the repetition after a pulse."""

    layer: int
    """Layer of the states: the pulse before the checkpoint plus one, 0 before the first pulse."""
    time: float
    """Time since the pulse [s]."""
    moment: tuple[float, float, float]
    """Gradient moment since the pulse [cycles/m]."""
    first: tuple[float, float, float]
    """∫ k dt since the pulse [s·cycles/m]."""
    second: float
    """∫ |k|² dt since the pulse [s·cycles²/m²]."""
    absolute: float
    """Time after the center of the first pulse [s]."""


class Timeline:
    """Times and gradient moments of a sequence, on the CPU in float64, to resolve checkpoints.

    The events of the plan know the gradient moment only at their ends; the moment at a checkpoint comes from the
    gradient waveforms of the block sequence. Within the event of a checkpoint, k changes linearly between the two
    for the diffusion weighting, as in `mr1.pdg.execute.moments`.
    """

    def __init__(self, plan: ExecutionPlan, events: EventSequence, sequence: Sequence, max_segment: float | None):
        """Collect the moments within every repetition and the centers and edges of the RF shapes."""
        end, first, second = (x.detach().cpu() for x in moments(plan, events))
        second = second.squeeze(-1)
        self.end, self.first, self.second = end, first, second
        counts = torch.tensor(events.event_counts)
        self.last_event = counts.cumsum(0) - 1
        self.first_event = self.last_event - counts + 1
        self.duration = end[self.last_event, 3]
        self.timing = Timing(sequence)
        with torch.no_grad():
            center, *_, shapes = lowering.pulses(self.timing, sequence.larmor_frequency, max_segment)
        self.start = center[0].detach().double().cpu()
        """Center of the first pulse from the start of the sequence [s]."""
        self.center = center.detach().double().cpu() - self.start
        self.halves = shapes.halves.detach().double().cpu()
        self.adc_event = plan.adc_event.cpu()
        self.event_repetition = plan.event_repetition.cpu()

    def moment(self, time: float) -> torch.Tensor:
        """Get the gradient moment [cycles/m] at ``time`` after the center of the first pulse, `(3,)`."""
        query = (self.start + time).to(self.timing.start)[None]
        with torch.no_grad():
            return self.timing.moments(query)[0].detach().double().cpu()

    def point(self, repetition: int, absolute: float) -> Point:
        """Get the point at ``absolute`` [s] after the center of the first pulse, after pulse ``repetition``."""
        if repetition < 0:
            return Point(0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, absolute)
        time = absolute - float(self.center[repetition])
        moment = self.moment(absolute) - self.moment(float(self.center[repetition]))
        events = range(int(self.first_event[repetition]), int(self.last_event[repetition]) + 1)
        event = next((e for e in events if float(self.end[e, 3]) >= time - TIME_TOLERANCE), events[-1])
        start = torch.zeros(4, dtype=torch.float64) if event == events[0] else self.end[event - 1]
        first = torch.zeros(3, dtype=torch.float64) if event == events[0] else self.first[event - 1]
        second = 0.0 if event == events[0] else float(self.second[event - 1])
        k_start, elapsed = start[:3], time - float(start[3])
        first = first + elapsed * (k_start + moment) / 2
        second = second + elapsed * float((k_start.square() + k_start * moment + moment.square()).sum()) / 3
        m, f = moment.tolist(), first.tolist()
        return Point(repetition + 1, time, (m[0], m[1], m[2]), (f[0], f[1], f[2]), second, absolute)

    def resolve(self, checkpoint: Checkpoint) -> Point:
        """Resolve a checkpoint."""
        pulses, samples = len(self.duration), len(self.adc_event)
        index, kind = checkpoint.index, checkpoint.kind
        if kind in ('before_pulse', 'after_pulse', 'time') and not 0 <= index < pulses:
            raise IndexError(f'Checkpoint {checkpoint.name!r}: no pulse {index}, the sequence has {pulses}')
        if kind == 'before_pulse':
            return self.point(index - 1, float(self.center[index] - self.halves[index, 0, 3]))
        if kind == 'after_pulse':
            return self.point(index, float(self.center[index] + self.halves[index, 1, 3]))
        if kind == 'sample':
            if not 0 <= index < samples:
                raise IndexError(f'Checkpoint {checkpoint.name!r}: no ADC sample {index}, the sequence has {samples}')
            event = int(self.adc_event[index])
            repetition = int(self.event_repetition[event])
            return self.point(repetition, float(self.center[repetition] + self.end[event, 3]))
        if kind == 'time':
            absolute = float(self.center[index]) + checkpoint.delay
            start = self.center - self.halves[:, 0, 3]
            stop = self.center + self.halves[:, 1, 3]
            inside = ((start + TIME_TOLERANCE < absolute) & (absolute < stop - TIME_TOLERANCE)) | (
                (self.center - absolute).abs() <= TIME_TOLERANCE
            )
            if bool(inside.any()):
                pulse = int(inside.nonzero()[0])
                raise ValueError(
                    f'Checkpoint {checkpoint.name!r} lies within pulse {pulse}: use Checkpoint.before or after'
                )
            repetition = int((self.center < absolute).sum()) - 1
            if (
                repetition >= 0
                and absolute - float(self.center[repetition]) > self.duration[repetition] + TIME_TOLERANCE
            ):
                raise ValueError(f'Checkpoint {checkpoint.name!r} lies after the end of the sequence')
            return self.point(repetition, absolute)
        raise ValueError(f'Unknown checkpoint kind {kind!r}')


def select(voxels: Voxels, voxel: torch.Tensor) -> tuple[Voxels, torch.Tensor]:
    """Get the voxels to simulate for a selection, and where the selected voxels are among them.

    With pools, all pools of the selected spatial voxels are simulated, ordered `(pools, spatial voxels)`.
    """
    voxel = voxel.to(voxels.device).flatten()
    spatial = None
    if voxels.exchange is None:
        simulated, position = voxel, torch.arange(len(voxel), device=voxels.device)
    else:
        pools, count = voxels.exchange.shape[0], voxels.exchange.shape[2]
        spatial = torch.unique(voxel % count)
        simulated = (torch.arange(pools, device=voxels.device)[:, None] * count + spatial).flatten()
        position = (voxel // count) * len(spatial) + torch.searchsorted(spatial, voxel % count)
    fields = {}
    for f in dataclasses.fields(voxels):
        value = getattr(voxels, f.name)
        if not isinstance(value, torch.Tensor) or f.name == 'nyquist':
            continue
        if f.name in ('coil', 'transmit'):
            fields[f.name] = value.index_select(1, simulated)
        elif f.name == 'exchange':
            assert spatial is not None
            fields[f.name] = value.index_select(2, spatial)
        else:
            fields[f.name] = value.index_select(0, simulated)
    return dataclasses.replace(voxels, **fields), position


@dataclass(frozen=True, eq=False)
class PDGInspector:
    """Inspect the magnetization at checkpoints with the PDG engine, see the module documentation.

    Implements `mr1.inspection.Inspector`: the sequence is lowered as for `mr1.pdg.execute`, and the plan must
    have its event layout.
    """

    sequence: Sequence
    """The block sequence."""
    plan: ExecutionPlan
    """The execution plan; ``Pruning.none()`` keeps all of the magnetization."""
    pulses: PulseModel = 'shaped'
    """The pulse model, see `mr1.pdg.execute`."""
    max_segment: float | None = None
    """The splitting of long pulses, see `mr1.pdg.lower`; a segment counts as a pulse."""

    def __call__(
        self, voxels: Voxels, checkpoints: SequenceType[Checkpoint], voxel: torch.Tensor | None = None
    ) -> PDGMagnetization:
        """Get the magnetization and the states of the voxels ``voxels[voxel]`` (default: all) at the checkpoints.

        Runs without gradients.
        """
        plan = self.plan
        if voxels.diffusion_tensor is not None or voxels.inflow is not None:
            raise ValueError('Checkpoint inspection does not support tensor diffusion or longitudinal input')
        if voxels.exchange is not None and bool(voxels.d.any()):
            raise ValueError('Checkpoint inspection does not support simultaneous diffusion and exchange')
        voxel = torch.arange(len(voxels), device=voxels.device) if voxel is None else voxel.flatten()
        events = lower(self.sequence, self.max_segment).to(plan.device)
        timeline = Timeline(plan, events, self.sequence, self.max_segment)
        points = [timeline.resolve(c) for c in checkpoints]
        with torch.no_grad():
            simulated, position = select(voxels, voxel)
            inputs = loop_inputs(plan, events, simulated, pulses=self.pulses)
            relax = inputs.relaxation
            values_re, values_im, _, _ = loop.forward(
                plan,
                inputs.initial.real.contiguous(),
                inputs.initial.imag.contiguous(),
                inputs.coefficients.real.contiguous(),
                inputs.coefficients.imag.contiguous(),
                inputs.exponents,
                relax.rates,
                relax.regrowth,
                relax.exchange,
                relax.index,
            )
            pathways = tuple(
                self._pathways(point, simulated, values_re, values_im, inputs.kt, position) for point in points
            )
        transverse = [p.transverse[:, None] for p in pathways]
        mxy = [torch.where(t, p.contribution, 0).sum(0) for t, p in zip(transverse, pathways, strict=True)]
        mz = [2 * torch.where(t, 0, p.contribution.real).sum(0) for t, p in zip(transverse, pathways, strict=True)]
        empty = torch.zeros((0, len(voxel)), dtype=voxels.complex_dtype, device=voxels.device)
        return PDGMagnetization(
            checkpoints=tuple(checkpoints),
            time=torch.tensor([p.absolute for p in points], dtype=torch.float64),
            voxel=voxel,
            mxy=torch.stack(mxy) if mxy else empty,
            mz=torch.stack(mz) if mz else empty.real,
            pulse=torch.tensor([p.layer - 1 for p in points]),
            pathways=pathways,
        )

    def _pathways(
        self,
        point: Point,
        voxels: Voxels,
        values_re: torch.Tensor,
        values_im: torch.Tensor,
        kt: torch.Tensor,
        position: torch.Tensor,
    ) -> Pathways:
        """Relax the states of the layer of ``point`` to it and encode them in the voxels."""
        plan, dtype, device = self.plan, voxels.dtype, voxels.device
        layer = point.layer
        rows = slice(plan.layer_starts[layer], plan.layer_starts[layer + 1])
        transverse = plan.transverse[rows]
        start = kt[rows]
        moment = torch.tensor(point.moment, dtype=torch.float64, device=device)
        k = start[:, :3] + torch.where(transverse[:, None], moment, 0.0)
        tau = start[:, 3] + transverse.double() * point.time

        # Decay since the pulse, as over a whole repetition in `mr1.pdg.execute.trajectories`.
        four_pi2 = 4 * math.pi**2
        k0 = start[:, :3]
        first = torch.tensor(point.first, dtype=torch.float64, device=device)
        b_longitudinal = four_pi2 * k0.square().sum(1) * point.time
        b_transverse = b_longitudinal + four_pi2 * (2 * (k0 * first).sum(1) + point.second)
        time = torch.full_like(b_longitudinal, point.time)
        zero = torch.zeros_like(time)
        exponents = torch.stack(
            (
                torch.where(transverse, b_transverse, b_longitudinal),
                torch.where(transverse, zero, time),
                torch.where(transverse, time, zero),
            ),
            dim=1,
        ).to(dtype)
        relax = relaxation(voxels, torch.tensor([point.time, 0.0], dtype=torch.float64, device=device))
        x_re, x_im = values_re[rows], values_im[rows]
        if relax.exchange is not None:
            x_re = loop.exchanged(x_re, relax.exchange[0], plan.longitudinal_counts[layer])
            x_im = loop.exchanged(x_im, relax.exchange[0], plan.longitudinal_counts[layer])
        x_re, x_im, _ = loop.relaxed(x_re, x_im, exponents, relax.rates, relax.regrowth[1])
        amplitude = torch.complex(x_re, x_im)
        if voxels.shift is not None:  # the chemical shift rotates the transverse magnetization itself
            turns = point.time * voxels.shift.double()
            shift = torch.polar(torch.ones_like(turns), (-2 * math.pi) * (turns - turns.round()))
            amplitude = torch.where(transverse[:, None], amplitude * shift.to(amplitude.dtype), amplitude)

        cycles = tau[:, None] * voxels.b0.double() + k @ voxels.pos.double().T
        magnitude = voxels.dephasing(k.to(dtype))[:, None] * torch.exp(-tau.abs().to(dtype)[:, None] * voxels.r2dash)
        encoding = magnitude * torch.polar(torch.ones_like(cycles), (-2 * math.pi) * (cycles - cycles.round())).to(
            voxels.complex_dtype
        )
        # The magnetization in the sense of the sequence is the conjugate of the engine's.
        contribution = (amplitude * encoding).conj()
        longitudinal, measured = plan.longitudinal_counts[layer], plan.measured_counts[layer]
        index = torch.arange(rows.stop - rows.start, device=device)
        return Pathways(
            state=index + rows.start,
            transverse=transverse,
            measured=(index >= longitudinal) & (index < longitudinal + measured),
            k=k,
            tau=tau,
            amplitude=amplitude[:, position],
            contribution=contribution[:, position],
        )
