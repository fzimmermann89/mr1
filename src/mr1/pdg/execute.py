"""The main pass: simulate all voxels on an execution plan."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from mr1.pdg import readout
from mr1.pdg.data import Voxels
from mr1.pdg.graph import ExecutionPlan
from mr1.pdg.loop import Loop
from mr1.pdg.lowering import EventSequence
from mr1.pdg.pulses import PulseModel, rf_coefficients

__all__ = ['PulseModel', 'VoxelMotion', 'execute', 'trajectories']

VoxelMotion = Callable[[torch.Tensor], torch.Tensor]
"""Positions [m] `(times, voxels, 3)` of the voxels at times [s] `(times,)` after the first pulse."""


def within_repetitions(plan: ExecutionPlan, values: torch.Tensor) -> torch.Tensor:
    """Sum ``values`` `(events, ...)` over the events of each repetition, up to and including every event."""
    # On CUDA, cumsum is only fast along the last axis of a contiguous tensor.
    total = values.movedim(0, -1).contiguous().cumsum(-1).movedim(-1, 0)
    before = torch.cat((torch.zeros_like(total[:1]), total))[plan.first_event]
    return total - before[plan.event_repetition]


def trajectories(
    plan: ExecutionPlan, seq: EventSequence, voxels: Voxels
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, readout.Pairs]:
    """Get the trajectory of every state from the gradient moments and the timing of the sequence.

    Computed in float64, because echoes form where large moments cancel.

    Parameters
    ----------
    plan
        The execution plan.
    seq
        The sequence, with the event layout of the plan.
    voxels
        The voxels, for their intra-voxel dephasing.

    Returns
    -------
        ``kt``: k (z, y, x) [cycles/m] and τ [s] of every state at the start of its repetition, `(states, 4)`.
        ``exponents``: what multiplies the rates (D, R1, R2) in the decay of every state over its
        repetition, `(states, 3)`. ``duration``: duration of every repetition [s]. The readout pairs.
    """
    # Moment and time at the end of every event, relative to the start of its repetition.
    step = torch.cat((seq.gradm, seq.event_time[:, None]), dim=1).double()
    end = within_repetitions(plan, step)
    k_start, k_end, duration = (end - step)[:, :3], end[:, :3], step[:, 3]
    first = within_repetitions(plan, duration[:, None] * (k_start + k_end) / 2)  # ∫ k dt
    second = within_repetitions(
        plan, duration * (k_start.square() + k_start * k_end + k_end.square()).sum(1) / 3
    )  # ∫ |k|² dt
    total, first_total, second_total = end[plan.last_event], first[plan.last_event], second[plan.last_event]

    # A state starts at sign · (start of its parent + what the parent moved in its repetition). This
    # recurrence over the ancestry is solved by pointer doubling.
    repetition = plan.state_repetition
    moved = torch.where((plan.transverse & plan.evolves)[:, None], total[repetition], 0.0)
    kt = plan.sign[:, None] * moved[plan.parent]
    scale, ancestor = plan.sign, plan.parent
    for _ in range(plan.doubling_steps):
        kt = kt + scale[:, None] * kt[ancestor]
        scale, ancestor = scale * scale[ancestor], ancestor[ancestor]
    k0 = kt[:, :3]

    # Decay of every state over its repetition: diffusion weighting b = 4π² ∫ |k0 + k(t)|² dt for
    # transverse states and 4π² |k0|² t for longitudinal ones, and the time for R1 or R2.
    four_pi2 = 4 * math.pi**2
    time = total[repetition, 3]
    b_longitudinal = four_pi2 * k0.square().sum(1) * time
    b_transverse = b_longitudinal + four_pi2 * (2 * (k0 * first_total[repetition]).sum(1) + second_total[repetition])
    zero = torch.zeros_like(time)
    exponents = torch.stack(
        (
            torch.where(plan.transverse, b_transverse, b_longitudinal),
            torch.where(plan.transverse, zero, time),
            torch.where(plan.transverse, time, zero),
        ),
        dim=1,
    )
    exponents = torch.where(plan.evolves[:, None], exponents, 0.0)

    # Readout pairs: the measured states at the ADC samples of their repetition.
    state, event = plan.pair_state, plan.pair_event
    k = k0[state] + end[event, :3]
    time = end[event, 3]
    pairs = readout.Pairs(
        tau=kt[state, 3] + time,
        k=k,
        time=time,
        b=four_pi2 * (k0[state].square().sum(1) * time + 2 * (k0[state] * first[event]).sum(1) + second[event]),
        scale=voxels.dephasing(k.to(voxels.dtype)),
    )
    return kt, exponents, total[:, 3], pairs


def motion_phase(
    plan: ExecutionPlan, seq: EventSequence, voxels: Voxels, voxel_motion: VoxelMotion
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the phase that moving voxels pick up from the gradients, in cycles.

    A transverse state picks up ``Σ (position - voxels.pos) · gradm`` over the events since its pulse,
    with the position at the middle of each event.

    Parameters
    ----------
    plan
        The execution plan.
    seq
        The sequence.
    voxels
        The voxels.
    voxel_motion
        Positions of the voxels over time.

    Returns
    -------
        The phase over each whole repetition `(repetitions, voxels)` and the phase at every ADC sample
        since the pulse of its repetition `(samples, voxels)`.
    """
    dtype = voxels.dtype
    duration = seq.event_time.double()
    middle = (duration.cumsum(0) - duration / 2).to(dtype)
    displacement = voxel_motion(middle) - voxels.pos  # (events, voxels, 3)
    cycles = within_repetitions(plan, (displacement * seq.gradm[:, None].to(dtype)).sum(-1).double()).to(dtype)
    return cycles[plan.last_event], cycles[plan.adc_event]


def execute(
    plan: ExecutionPlan,
    seq: EventSequence,
    voxels: Voxels,
    initial_mag: torch.Tensor | None = None,
    voxel_motion: VoxelMotion | None = None,
    pulses: PulseModel = 'shaped',
) -> torch.Tensor:
    """Simulate a sequence on voxels with the states of an execution plan.

    Differentiable (first order) with respect to all floating-point tensors of the sequence and the
    voxels, ``initial_mag`` and the positions returned by ``voxel_motion``.

    Parameters
    ----------
    plan
        The execution plan, see `mr1.pdg.build_plan`. The sequence must have its event layout.
    seq
        The sequence.
    voxels
        The voxels; their dtype sets the precision.
    initial_mag
        Longitudinal magnetization before the first pulse relative to ``m0``, `(voxels,)`. Only its
        real part matters. Default: relaxed (1).
    voxel_motion
        Positions of the voxels during the events; pulses act at ``voxels.pos``. A state picks up the
        phase ``-2π Σ (position - voxels.pos) · gradm`` with the position at the middle of each event.
    pulses
        ``'shaped'``: finite pulses from ``seq.pulses``. ``'instantaneous'``: rotations by ``seq.angle``.

    Returns
    -------
        The signal of every ADC sample (in time order) and coil, complex `(samples, coils)`.
    """
    if voxels.device != plan.device or seq.device != plan.device:
        raise ValueError(f'The plan is on {plan.device}, the sequence on {seq.device}, the voxels on {voxels.device}')
    if seq.event_counts != plan.event_counts or not torch.equal(seq.adc, plan.adc):
        raise ValueError('The event layout of the sequence differs from that of the plan: build a new plan')
    dtype, complex_dtype = voxels.dtype, voxels.complex_dtype

    _, exponents, duration, pairs = trajectories(plan, seq, voxels)
    coefficients = rf_coefficients(seq, voxels, pulses)
    motion = None
    if voxel_motion is not None:
        # The pulse reads transverse states (relations ++, z+ and, conjugated, -+) with the phase of
        # the repetition before it.
        over_repetition, motion = motion_phase(plan, seq, voxels, voxel_motion)
        moved = torch.polar(torch.ones_like(over_repetition), (-2 * math.pi) * over_repetition)
        moved = torch.cat((torch.ones_like(moved[:1]), moved[:-1]))
        one = torch.ones_like(moved)
        coefficients = coefficients * torch.stack((moved, one, moved, one, moved.conj(), one), dim=1)

    # T1 regrowth of Z(0, 0) in the repetition before every pulse; Z stands for Mz / 2.
    regrowth = -torch.expm1(-duration[:-1].to(dtype)[:, None] * voxels.r1) / 2
    regrowth = torch.cat((torch.zeros_like(voxels.r1)[None], regrowth))
    initial = (
        torch.full((len(voxels),), 0.5, dtype=complex_dtype, device=plan.device)
        if initial_mag is None
        else initial_mag.to(complex_dtype) / 2
    )
    measured_re, measured_im = Loop.apply(
        plan,
        initial.real.contiguous(),
        initial.imag.contiguous(),
        coefficients.real.contiguous(),
        coefficients.imag.contiguous(),
        exponents.to(dtype),
        torch.stack((voxels.d, voxels.r1, voxels.r2)),
        regrowth,
    )
    signal = readout.measure(plan, pairs, voxels, measured_re, measured_im, motion)
    receiver = seq.adc_phase[plan.adc_event]
    return signal * torch.polar(torch.ones_like(receiver), receiver).to(complex_dtype)[:, None]
