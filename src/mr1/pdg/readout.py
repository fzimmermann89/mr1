"""Readout: the signal of all (measured state, ADC sample) pairs, summed over voxels, and its adjoint.

The weight of a pair in a voxel is ``scale · exp(-decay · rates) · exp(-2πi phase)`` with
``decay · rates = |τ| R2' + t R2 + b D`` and ``phase = τ B0 + k · pos + t · shift`` (plus motion), with the
time ``t`` since the pulse and the chemical shift of the voxel. It is
recomputed in the forward and in the backward pass, block by block: a block is a range of measured
states times a range of their ADC samples, so that all its tensors are `(states, samples, …)`.

Every sum is a reduction over the last axis of a broadcast expression. `torch.compile` fuses such
reductions with the weights and with each other when their results are stacked, so nothing of
size pairs × voxels is stored (except the gradient of the weighted values with several coils, and
the phase and receive sensitivity of moving voxels). Complex values are pairs of real tensors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch.autograd.function import once_differentiable

from mr1.pdg.data import Voxels

if TYPE_CHECKING:
    from mr1.pdg.graph import ExecutionPlan

BLOCK_ELEMENTS = 2**27
"""Largest number of (pair, voxel) weights of a block."""
COIL_CHUNK = 8
"""Coils that a kernel call handles. The sums over this many coils still compile into one kernel that
computes every weight once; with many more, the compiler splits them and stores the weights."""


@dataclass(frozen=True)
class Pairs:
    """Trajectory of the readout pairs (measured state, ADC sample of its repetition), grouped by state."""

    tau: torch.Tensor
    """Dephasing time of the state at the sample [s], `(pairs,)`."""
    k: torch.Tensor
    """Position of the state in k-space (z, y, x) at the sample [cycles/m], `(pairs, 3)`."""
    time: torch.Tensor
    """Time since the pulse [s], `(pairs,)`."""
    b: torch.Tensor
    """Diffusion weighting since the pulse [s/m²], `(pairs,)`."""
    scale: torch.Tensor
    """Intra-voxel dephasing at ``k``, `(pairs,)`."""


def weights(
    phase: torch.Tensor,
    decay: torch.Tensor,
    voxel_phase: torch.Tensor,
    voxel_decay: torch.Tensor,
    motion: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get the readout weights without their scale, real and imaginary.

    The rows of the pair properties must broadcast against the rows of the voxel properties, which
    sets the layout of the result.

    Parameters
    ----------
    phase
        τ [s], k (z, y, x) [cycles/m] and time since the pulse [s] of the pairs, `(5, ...)`.
    decay
        |τ| [s], time since the pulse [s] and diffusion weighting [s/m²] of the pairs, `(3, ...)`.
    voxel_phase
        B0 [Hz], position (z, y, x) [m] and chemical shift [Hz] of the voxels, `(5, ...)`.
    voxel_decay
        R2', R2 [1/s] and D [m²/s] of the voxels, `(3, ...)`.
    motion
        Phase of moving voxels for every pair [cycles], in the layout of the result, or None.
    """
    # The products are spelled out so that the compiler fuses them with the sums that use the weights.
    cycles = (
        phase[0] * voxel_phase[0]
        + phase[1] * voxel_phase[1]
        + phase[2] * voxel_phase[2]
        + phase[3] * voxel_phase[3]
        + phase[4] * voxel_phase[4]
    )
    if motion is not None:
        cycles = cycles + motion
    angle = (-2 * math.pi) * cycles
    magnitude = torch.exp(-(decay[0] * voxel_decay[0] + decay[1] * voxel_decay[1] + decay[2] * voxel_decay[2]))
    return magnitude * torch.cos(angle), magnitude * torch.sin(angle)


@torch.compile(dynamic=True)
def measure_block(
    x_re: torch.Tensor,
    x_im: torch.Tensor,
    phase: torch.Tensor,
    decay: torch.Tensor,
    scale: torch.Tensor,
    voxel_phase: torch.Tensor,
    voxel_decay: torch.Tensor,
    coil_re: torch.Tensor,
    coil_im: torch.Tensor,
    motion: torch.Tensor | None,
) -> torch.Tensor:
    """Get the signal of the pairs of a block, `(2, states, samples, coils)` (real, imaginary).

    Parameters
    ----------
    x_re, x_im
        Values of the measured states of the block, `(states, voxels)`.
    phase, decay, voxel_phase, voxel_decay
        As in `weights`.
    scale
        Intra-voxel dephasing of every pair, `(states, samples)`.
    coil_re, coil_im
        Receive sensitivity times m0 of every voxel, `(voxels, coils)`, or of moving voxels at every pair,
        `(states, samples, voxels, coils)`.
    motion
        Phase of moving voxels for every pair [cycles], `(states, samples, voxels)`, or None.
    """
    w_re, w_im = weights(
        phase.movedim(2, 0)[..., None], decay.movedim(2, 0)[..., None], voxel_phase, voxel_decay, motion
    )
    x_re, x_im = x_re[:, None], x_im[:, None]
    y_re = scale[:, :, None] * (x_re * w_re - x_im * w_im)
    y_im = scale[:, :, None] * (x_re * w_im + x_im * w_re)
    # A loop over the coils: the compiler turns all these sums into one kernel that computes every
    # weight once, whatever the number of coils (a broadcast over a coil axis does not).
    coils = range(coil_re.shape[-1])
    signal_re = [(y_re * coil_re[..., c] - y_im * coil_im[..., c]).sum(2) for c in coils]
    signal_im = [(y_re * coil_im[..., c] + y_im * coil_re[..., c]).sum(2) for c in coils]
    return torch.stack((torch.stack(signal_re, dim=2), torch.stack(signal_im, dim=2)))


@torch.compile(dynamic=True)
def adjoint_voxels(
    g_re: torch.Tensor,
    g_im: torch.Tensor,
    x_re: torch.Tensor,
    x_im: torch.Tensor,
    phase: torch.Tensor,
    decay: torch.Tensor,
    scale: torch.Tensor,
    voxel_phase: torch.Tensor,
    voxel_decay: torch.Tensor,
    coil_re: torch.Tensor,
    coil_im: torch.Tensor,
    motion: torch.Tensor | None,
    per_sample: bool,
    coil_needed: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Gradients of `measure_block` per state and voxel: sums over the samples, on `(states, voxels, samples)`.

    Parameters
    ----------
    g_re, g_im
        Gradient of the signal of the pairs, `(states, samples, coils)`.
    x_re, x_im, phase, decay, scale, voxel_phase, voxel_decay, motion
        As in `measure_block`.
    coil_re, coil_im
        Receive sensitivity times m0, `(voxels, 1, coils)`, or at every pair `(states, voxels, samples, coils)`.
    per_sample
        Whether the receive sensitivity is given at every pair.
    coil_needed
        Whether to get the gradients of ``coil_re`` and ``coil_im``.

    Returns
    -------
        Stacked `(10, states, voxels)`: the gradients of ``x_re``, ``x_im``, the three rows of
        ``voxel_decay`` and the five rows of ``voxel_phase``. The gradients of ``coil_re`` and ``coil_im``
        per state, `(2, states, voxels, coils)`, or per pair `(2, states, voxels, samples, coils)`, or None if not
        ``coil_needed``. The gradient of
        ``motion`` `(states, voxels, samples)`, or None.
    """
    moved = None if motion is None else motion.transpose(1, 2)
    w_re, w_im = weights(
        phase.movedim(2, 0)[:, :, None],
        decay.movedim(2, 0)[:, :, None],
        voxel_phase[:, :, None],
        voxel_decay[:, :, None],
        moved,
    )
    # The gradient of a value for every sample is a = scale · signal gradient · conj(coil) · conj(weight);
    # the gradients of the logarithm of the weight's magnitude and of its phase [cycles] follow from conj(value) · a.
    coils = range(coil_re.shape[-1])
    y_re, y_im = torch.zeros_like(w_re), torch.zeros_like(w_re)
    for c in coils:
        y_re = y_re + g_re[:, None, :, c] * coil_re[..., c] + g_im[:, None, :, c] * coil_im[..., c]
        y_im = y_im + g_im[:, None, :, c] * coil_re[..., c] - g_re[:, None, :, c] * coil_im[..., c]
    a_re = scale[:, None] * (y_re * w_re + y_im * w_im)
    a_im = scale[:, None] * (y_im * w_re - y_re * w_im)
    log_gradient = x_re[:, :, None] * a_re + x_im[:, :, None] * a_im
    cycles_gradient = (-2 * math.pi) * (x_re[:, :, None] * a_im - x_im[:, :, None] * a_re)
    rows = [a_re.sum(2), a_im.sum(2)]
    rows += [-(log_gradient * decay[:, None, :, i]).sum(2) for i in range(3)]
    rows += [(cycles_gradient * phase[:, None, :, i]).sum(2) for i in range(5)]
    if not coil_needed:
        return torch.stack(rows), None, None if motion is None else cycles_gradient
    v_re = scale[:, None] * (x_re[:, :, None] * w_re - x_im[:, :, None] * w_im)
    v_im = scale[:, None] * (x_re[:, :, None] * w_im + x_im[:, :, None] * w_re)
    coil_gradient_re = [v_re * g_re[:, None, :, c] + v_im * g_im[:, None, :, c] for c in coils]
    coil_gradient_im = [v_re * g_im[:, None, :, c] - v_im * g_re[:, None, :, c] for c in coils]
    if not per_sample:
        coil_gradient_re = [gradient.sum(2) for gradient in coil_gradient_re]
        coil_gradient_im = [gradient.sum(2) for gradient in coil_gradient_im]
    coil_gradient = torch.stack((torch.stack(coil_gradient_re, dim=-1), torch.stack(coil_gradient_im, dim=-1)))
    return torch.stack(rows), coil_gradient, None if motion is None else cycles_gradient


@torch.compile(dynamic=True)
def adjoint_pairs(
    g_re: torch.Tensor,
    g_im: torch.Tensor,
    x_re: torch.Tensor,
    x_im: torch.Tensor,
    phase: torch.Tensor,
    decay: torch.Tensor,
    scale: torch.Tensor,
    voxel_phase: torch.Tensor,
    voxel_decay: torch.Tensor,
    coil_re: torch.Tensor,
    coil_im: torch.Tensor,
    motion: torch.Tensor | None,
) -> torch.Tensor:
    """Gradients of `measure_block` per pair: sums over the voxels, on `(states, samples, voxels)`.

    Parameters
    ----------
    g_re, g_im, x_re, x_im, phase, decay, scale, voxel_phase, voxel_decay, coil_re, coil_im, motion
        As in `measure_block`.

    Returns
    -------
        Stacked `(9, states, samples)`: the gradients of ``scale``, the three columns of ``decay`` and the
        five columns of ``phase``.
    """
    w_re, w_im = weights(
        phase.movedim(2, 0)[..., None], decay.movedim(2, 0)[..., None], voxel_phase, voxel_decay, motion
    )
    y_re, y_im = torch.zeros_like(w_re), torch.zeros_like(w_re)
    for c in range(coil_re.shape[-1]):
        y_re = y_re + g_re[:, :, c, None] * coil_re[..., c] + g_im[:, :, c, None] * coil_im[..., c]
        y_im = y_im + g_im[:, :, c, None] * coil_re[..., c] - g_re[:, :, c, None] * coil_im[..., c]
    v_re, v_im = x_re[:, None] * w_re - x_im[:, None] * w_im, x_re[:, None] * w_im + x_im[:, None] * w_re
    pair_log = v_re * y_re + v_im * y_im  # without the scale
    pair_cycles = (-2 * math.pi) * scale[:, :, None] * (v_re * y_im - v_im * y_re)
    pairs = [pair_log.sum(2)]
    pairs += [-(scale[:, :, None] * pair_log * voxel_decay[i]).sum(2) for i in range(3)]
    pairs += [(pair_cycles * voxel_phase[i]).sum(2) for i in range(5)]
    return torch.stack(pairs)


def blocks(plan: ExecutionPlan, voxel_count: int) -> list[tuple[int, int, int, int]]:
    """Split the readout pairs into blocks ``(first row, rows, first pair, samples)`` of bounded size.

    A block holds the pairs of ``rows`` measured states with ``samples`` ADC samples each, or a
    range of the samples of one state if a single state exceeds the size.
    """
    limit = max(1, BLOCK_ELEMENTS // max(1, voxel_count))
    result: list[tuple[int, int, int, int]] = []
    for first_row, rows, first_pair, samples in plan.readout_runs:
        if samples > limit:
            result.extend(
                (first_row + row, 1, first_pair + row * samples + lo, min(limit, samples - lo))
                for row in range(rows)
                for lo in range(0, samples, limit)
            )
        else:
            step = limit // samples
            result.extend(
                (first_row + lo, min(step, rows - lo), first_pair + lo * samples, samples)
                for lo in range(0, rows, step)
            )
    return result


def coil_block(coil: torch.Tensor, sample: torch.Tensor, rows: int, samples: int, layout: str) -> torch.Tensor:
    """Get the receive sensitivity of a block of pairs in the layout of a kernel.

    Parameters
    ----------
    coil
        Receive sensitivity times m0 (real or imaginary part), `(voxels, coils)`, or of moving voxels at
        every ADC sample, `(samples, voxels, coils)`.
    sample
        ADC sample of every pair of the block, `(rows · samples,)`.
    rows, samples
        Layout of the block.
    layout
        ``'pairs'`` for `measure_block` and `adjoint_pairs`, ``'voxels'`` for `adjoint_voxels`.
    """
    if coil.ndim == 2:
        return coil if layout == 'pairs' else coil[:, None]
    block = coil[sample].unflatten(0, (rows, samples))
    return block if layout == 'pairs' else block.transpose(1, 2)


class Readout(torch.autograd.Function):
    """The readout with its hand-written adjoint, which recomputes the weights block by block."""

    @staticmethod
    def forward(
        ctx: Any,
        plan: ExecutionPlan,
        measured_re: torch.Tensor,
        measured_im: torch.Tensor,
        phase: torch.Tensor,
        decay: torch.Tensor,
        scale: torch.Tensor,
        voxel_phase: torch.Tensor,
        voxel_decay: torch.Tensor,
        coil_re: torch.Tensor,
        coil_im: torch.Tensor,
        motion: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the signal of every ADC sample and coil, `(samples, coils)` real and imaginary.

        Parameters
        ----------
        ctx
            Autograd context.
        plan
            The execution plan.
        measured_re, measured_im
            Values of the measured states, `(measured states, voxels)`.
        phase, decay, scale
            τ, k and time `(pairs, 5)`, decay exponents `(pairs, 3)` and dephasing `(pairs,)`, see `measure_block`.
        voxel_phase, voxel_decay
            Voxel properties, see `weights`.
        coil_re, coil_im
            Receive sensitivity times m0 of every voxel, `(voxels, coils)`, or of moving voxels at every ADC
            sample, `(samples, voxels, coils)`.
        motion
            Phase of moving voxels at every ADC sample [cycles], `(samples, voxels)`, or None.
        """
        # The kernels must not see tensors that require gradients.
        tensors = tuple(
            x.detach()
            for x in (measured_re, measured_im, phase, decay, scale, voxel_phase, voxel_decay, coil_re, coil_im)
        )
        motion = None if motion is None else motion.detach()
        measured_re, measured_im, phase, decay, scale, voxel_phase, voxel_decay, coil_re, coil_im = tensors
        signal = torch.zeros((2, len(plan.adc_event), coil_re.shape[-1]), dtype=coil_re.dtype, device=coil_re.device)
        for first_row, rows, first_pair, samples in blocks(plan, block_voxels(coil_re)):
            pairs = slice(first_pair, first_pair + rows * samples)
            sample = plan.pair_sample[pairs]
            for coils in range(0, coil_re.shape[-1], COIL_CHUNK):
                chunk = slice(coils, coils + COIL_CHUNK)
                block = measure_block(
                    measured_re[first_row : first_row + rows],
                    measured_im[first_row : first_row + rows],
                    phase[pairs].unflatten(0, (rows, samples)),
                    decay[pairs].unflatten(0, (rows, samples)),
                    scale[pairs].unflatten(0, (rows, samples)),
                    voxel_phase,
                    voxel_decay,
                    coil_block(coil_re[..., chunk], sample, rows, samples, 'pairs'),
                    coil_block(coil_im[..., chunk], sample, rows, samples, 'pairs'),
                    None if motion is None else motion[sample].unflatten(0, (rows, samples)),
                )
                signal[:, :, chunk].index_add_(1, sample, block.flatten(1, 2))
        ctx.saved = (plan, *tensors, motion)
        return signal[0], signal[1]

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, signal_re: torch.Tensor, signal_im: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Get the gradients of the arguments of `forward` from the gradient of the signal."""
        plan, measured_re, measured_im, phase, decay, scale, voxel_phase, voxel_decay, coil_re, coil_im, motion = (
            ctx.saved
        )
        per_sample = coil_re.ndim == 3
        # Autograd says which gradients it needs: those per state and voxel (values, voxels, coils, motion)
        # and those per pair (trajectory) come from different kernels.
        by_voxels = any(ctx.needs_input_grad[i] for i in (1, 2, 6, 7, 8, 9, 10))
        by_pairs = any(ctx.needs_input_grad[3:6])
        seed_re, seed_im = torch.zeros_like(measured_re), torch.zeros_like(measured_im)
        pair_gradient = torch.zeros((9, len(plan.pair_sample)), dtype=scale.dtype, device=scale.device)
        voxel_gradient = torch.zeros((8, coil_re.shape[-2]), dtype=scale.dtype, device=scale.device)
        coil_gradient = (
            torch.zeros((2, *coil_re.shape), dtype=scale.dtype, device=scale.device)
            if any(ctx.needs_input_grad[8:10])
            else None
        )
        motion_gradient = None if motion is None else torch.zeros_like(motion)
        for first_row, rows, first_pair, samples in blocks(plan, block_voxels(coil_re)):
            pairs = slice(first_pair, first_pair + rows * samples)
            sample = plan.pair_sample[pairs]
            for coils in range(0, coil_re.shape[-1], COIL_CHUNK):
                chunk = slice(coils, coils + COIL_CHUNK)
                arguments = (
                    signal_re[sample][:, chunk].unflatten(0, (rows, samples)),
                    signal_im[sample][:, chunk].unflatten(0, (rows, samples)),
                    measured_re[first_row : first_row + rows],
                    measured_im[first_row : first_row + rows],
                    phase[pairs].unflatten(0, (rows, samples)),
                    decay[pairs].unflatten(0, (rows, samples)),
                    scale[pairs].unflatten(0, (rows, samples)),
                    voxel_phase,
                    voxel_decay,
                )
                moved = None if motion is None else motion[sample].unflatten(0, (rows, samples))
                if by_voxels:
                    coils_voxels = (
                        coil_block(x[..., chunk], sample, rows, samples, 'voxels') for x in (coil_re, coil_im)
                    )
                    by_voxel, by_coil, by_motion = adjoint_voxels(
                        *arguments, *coils_voxels, moved, per_sample, coil_gradient is not None
                    )
                    seed_re[first_row : first_row + rows] += by_voxel[0]
                    seed_im[first_row : first_row + rows] += by_voxel[1]
                    voxel_gradient += by_voxel[2:].sum(1)
                    if coil_gradient is not None and by_coil is not None:
                        if per_sample:  # (2, rows, voxels, samples, coils) to the ADC samples of the pairs
                            coil_gradient[..., chunk].index_add_(1, sample, by_coil.transpose(2, 3).flatten(1, 2))
                        else:
                            coil_gradient[..., chunk] += by_coil.sum(1)
                    if motion_gradient is not None and by_motion is not None:
                        motion_gradient.index_add_(0, sample, by_motion.transpose(1, 2).flatten(0, 1))
                if by_pairs:
                    coils_pairs = (
                        coil_block(x[..., chunk], sample, rows, samples, 'pairs') for x in (coil_re, coil_im)
                    )
                    pair_gradient[:, pairs] += adjoint_pairs(*arguments, *coils_pairs, moved).flatten(1)
        return (
            None,
            seed_re,
            seed_im,
            pair_gradient[4:].T,
            pair_gradient[1:4].T,
            pair_gradient[0],
            voxel_gradient[3:],
            voxel_gradient[:3],
            None if coil_gradient is None else coil_gradient[0],
            None if coil_gradient is None else coil_gradient[1],
            motion_gradient,
        )


def block_voxels(coil: torch.Tensor) -> int:
    """Get the number of voxels that bounds the size of a block: more with a receive sensitivity at every pair."""
    return coil.shape[-2] * (min(coil.shape[-1], COIL_CHUNK) if coil.ndim == 3 else 1)


def measure(
    plan: ExecutionPlan,
    pairs: Pairs,
    voxels: Voxels,
    measured_re: torch.Tensor,
    measured_im: torch.Tensor,
    motion: torch.Tensor | None = None,
    receive: torch.Tensor | None = None,
) -> torch.Tensor:
    """Get the signal of every ADC sample and coil before the receiver phase, complex `(samples, coils)`.

    Parameters
    ----------
    plan
        The execution plan.
    pairs
        Trajectory of the readout pairs.
    voxels
        The voxels; their dtype sets the precision.
    measured_re, measured_im
        Values of the measured states right after their pulse, `(measured states, voxels)`.
    motion
        Phase of moving voxels at every ADC sample [cycles], `(samples, voxels)`, or None.
    receive
        Receive sensitivity of moving voxels at every ADC sample, complex `(coils, samples, voxels)`, in place of
        ``voxels.coil``. None: ``voxels.coil``.
    """
    dtype = voxels.dtype
    coil = (voxels.coil * voxels.m0).T if receive is None else (receive * voxels.m0).permute(1, 2, 0)
    coil = coil.to(voxels.complex_dtype)
    shift = torch.zeros_like(voxels.b0) if voxels.shift is None else voxels.shift
    signal_re, signal_im = Readout.apply(
        plan,
        measured_re,
        measured_im,
        torch.cat((pairs.tau[:, None], pairs.k, pairs.time[:, None]), dim=1).to(dtype),
        torch.stack((pairs.tau.abs(), pairs.time, pairs.b), dim=1).to(dtype),
        pairs.scale.to(dtype),
        torch.cat((voxels.b0[None], voxels.pos.T, shift[None])),
        torch.stack((voxels.r2dash, voxels.r2, voxels.d)),
        coil.real.contiguous(),
        coil.imag.contiguous(),
        motion,
    )
    return torch.complex(signal_re, signal_im)
