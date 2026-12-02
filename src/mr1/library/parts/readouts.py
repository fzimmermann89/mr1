# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Readouts: spin-echo lines, multi-echo trains, spiral arms, and noise scans.

A readout that spans several blocks is a `mr1.seq.Sequence` to add with ``seq += readout``.
"""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

import mr1.seq as pp
from mr1.library.parts.pulses import slice_selective_pulse
from mr1.library.parts.sampling import variable_density_spiral
from mr1.library.parts.system import rasters
from mr1.library.parts.timing import echo_time, fill_delay, readout_flat_time, wait
from mr1.seq.system import round_to_raster


def noise_scan(adc: pp.ADC, system: pp.Opts, partition_label: str = 'SLC') -> pp.Sequence:
    """Get an ADC without RF for a noise measurement, labelled ``NOISE``."""
    return pp.Sequence(
        [
            pp.Block(labels=(pp.make_label('LIN', 0), pp.make_label(partition_label, 0))),
            pp.Block(adc=adc, labels=(pp.make_label('NOISE', True),)),
            pp.Block(labels=(pp.make_label('NOISE', False),)),
            *wait(system.rf_dead_time),
        ]
    )


@dataclass(frozen=True)
class LineReadout:
    """Gradients and ADC that read one straight k-space line through the center."""

    gx: pp.TrapezoidGradient
    adc: pp.ADC
    gx_pre: pp.TrapezoidGradient
    gx_post: pp.TrapezoidGradient
    """Rewinder: after it, the readout moment is zero."""

    def line(
        self,
        gy_pre: pp.TrapezoidGradient,
        gz_post: pp.TrapezoidGradient,
        labels: tuple[pp.Label, ...] = (),
        gz_pre: pp.TrapezoidGradient | None = None,
        phase: float = 0.0,
    ) -> pp.Sequence:
        """Get the blocks of a line: pre-phasers with `gz_pre` and `labels`, the readout, rewinders with `gz_post`.

        `phase` is the phase of the ADC [rad], e.g. that of the RF pulse with RF spoiling.
        """
        return pp.Sequence(
            [
                pp.Block(gx=self.gx_pre, gy=gy_pre, gz=gz_pre, labels=labels),
                pp.Block(gx=self.gx, adc=self.adc.replace(phase_offset=phase)),
                pp.Block(gx=self.gx_post, gy=pp.scale_grad(gy_pre, -1), gz=gz_post),
            ]
        )


def line_readout(
    system: pp.Opts, *, fov: float, n_readout: int, flat_time: float, oversampling: int = 1, pre_duration: float = 1e-3
) -> LineReadout:
    """Get a readout of ``n_readout * oversampling`` samples during the flat top, with pre-phaser and rewinder.

    Sample ``n / 2`` is the k-space center, so the samples match an FFT.
    """
    n_samples = n_readout * oversampling
    delta_k = 1 / (fov * oversampling)
    gx = pp.make_trapezoid('x', flat_area=n_samples * delta_k, flat_time=flat_time, system=system)
    adc = pp.make_adc(n_samples, duration=gx.flat_time, delay=gx.rise_time, system=system)
    gx_pre = pp.make_trapezoid('x', area=-gx.area / 2 - delta_k / 2, duration=pre_duration, system=system)
    gx_post = pp.make_trapezoid('x', area=-gx.area / 2 + delta_k / 2, duration=pre_duration, system=system)
    return LineReadout(gx, adc, gx_pre, gx_post)


def spin_echo_lines(
    system: pp.Opts,
    *,
    fov: float,
    n_readout: int,
    n_phase_encoding: int,
    slice_thickness: float,
    te: float | None = None,
    contrast: int = 0,
    adc_dwell: float | None = None,
    spoiler_duration: float | None = None,
) -> tuple[list[pp.Sequence], float]:
    """Get slice-selective spin echoes, one per phase encoding line, labelled ``LIN`` and ``ECO`` (`contrast`).

    Each line is a 90° sinc pulse, a 180° sinc pulse between two crushers, a Cartesian readout of
    `n_readout` samples with `adc_dwell` (None: the gradient raster time), and a crusher. Delays
    before and after the refocusing pulse put the spin echo on the k-space center, up to the block raster.
    All lines share the excitation and refocusing blocks.

    Returns
    -------
        The lines and the echo time [s]: `te` on the block raster, or the shortest one for `te` None.
    """
    rf90, gz90, _ = slice_selective_pulse(system, math.pi / 2, slice_thickness)
    gz90_reph = pp.make_trapezoid('z', area=-gz90.area / 2, duration=1e-3, system=system)
    rf180, gz180, _ = slice_selective_pulse(
        system, math.pi, slice_thickness, duration=2.56e-3, phase_offset=math.pi / 2, use='refocusing'
    )
    flat_time = n_readout * (rasters(system).grad if adc_dwell is None else adc_dwell)
    readout = line_readout(system, fov=fov, n_readout=n_readout, flat_time=flat_time)
    gz_spoil = pp.make_trapezoid('z', area=4 / slice_thickness, duration=spoiler_duration, system=system)

    def encoding(index: int) -> pp.Sequence:
        gy_pre = pp.make_trapezoid('y', area=(index - n_phase_encoding / 2) / fov, duration=1e-3, system=system)
        return readout.line(gy_pre, gz_spoil, (pp.make_label('LIN', index), pp.make_label('ECO', contrast)))

    excitation = pp.Sequence([pp.Block(rf=rf90, gz=gz90), pp.Block(gz=gz90_reph)])
    refocusing = pp.Sequence([pp.Block(gz=gz_spoil), pp.Block(rf=rf180, gz=gz180), pp.Block(gz=gz_spoil)])

    # without delays: from the center of the excitation to the center of the refocusing, and on to the k-space center
    shortest = excitation + refocusing + encoding(0)
    excitation_to_refocusing = float(shortest.rf_times().refocusing[0] - shortest.rf_times().excitation[0])
    refocusing_to_center = echo_time(shortest) - excitation_to_refocusing
    min_te = 2 * max(excitation_to_refocusing, refocusing_to_center)
    target = min_te if te is None else te
    delay1 = fill_delay(target / 2, excitation_to_refocusing, system, 'TE / 2')
    delay2 = fill_delay(target / 2, refocusing_to_center, system, 'TE / 2')

    lines = [excitation + wait(delay1) + refocusing + wait(delay2) + encoding(i) for i in range(n_phase_encoding)]
    return lines, excitation_to_refocusing + delay1 + refocusing_to_center + delay2


@dataclass(frozen=True)
class MultiEchoReadout:
    """Gradients and ADC of a bipolar multi-echo readout with partial echo."""

    gx: pp.TrapezoidGradient
    adc: pp.ADC
    gx_pre: pp.TrapezoidGradient
    """Pre-phaser before the first echo."""
    gx_post: pp.TrapezoidGradient
    """Re-phaser after a positive readout."""
    gx_between: pp.TrapezoidGradient
    """Gradient between two echoes, to be played with the sign of the next readout."""
    n_pre_echo: int
    """Samples before the echo sample."""


def multi_echo_readout(
    system: pp.Opts,
    *,
    fov: float,
    n_readout: int,
    bandwidth_per_pixel: float,
    partial_echo: float = 0.7,
    pre_duration: float = 0.8e-3,
    oversampling: float = 2.0,
) -> MultiEchoReadout:
    """Get the gradients and ADC of a multi-echo readout; `echo_train` assembles them.

    The readout takes about ``1 / bandwidth_per_pixel``, on the gradient and ADC rasters. With a partial
    echo, the samples before the echo are fewer and the pre-phaser is shorter than `pre_duration`.
    """
    n_samples = int(n_readout * oversampling * partial_echo)
    flat_time = readout_flat_time(n_samples, 1.0 / (bandwidth_per_pixel * n_samples), system)
    delta_k = 1 / (fov * oversampling)
    n_post_echo = int(n_readout * oversampling / 2 - 1)
    n_post_echo += (n_post_echo + 1) % 2  # odd
    n_pre_echo = int(n_readout * partial_echo * oversampling - n_post_echo - 1)
    n_pre_echo += n_pre_echo % 2  # even
    n_samples = n_pre_echo + 1 + n_post_echo
    flat_time = readout_flat_time(n_samples, flat_time / n_samples, system)
    gx = pp.make_trapezoid('x', flat_area=n_samples * delta_k, flat_time=flat_time, system=system)
    adc = pp.make_adc(n_samples, duration=gx.flat_time, delay=gx.rise_time, system=system)
    gx_pre = pp.make_trapezoid(
        'x',
        area=-(gx.amplitude * gx.rise_time / 2 + delta_k * (n_pre_echo + 0.5)),
        duration=round_to_raster(pre_duration * partial_echo, system.grad_raster_time),
        system=system,
    )
    gx_post = pp.make_trapezoid(
        'x',
        area=-(gx.amplitude * gx.fall_time / 2 + delta_k * (n_post_echo + 0.5)),
        duration=pre_duration,
        system=system,
    )
    gx_between = pp.make_trapezoid('x', area=gx_pre.area - gx_post.area, duration=pre_duration, system=system)
    return MultiEchoReadout(gx, adc, gx_pre, gx_post, gx_between, n_pre_echo)


def echo_train(
    readout: MultiEchoReadout,
    n_echoes: int,
    system: pp.Opts,
    *,
    delta_te: float | None = None,
    sign: int = 1,
    phase: float = 0.0,
) -> tuple[pp.Sequence, list[float]]:
    """Get `n_echoes` bipolar readouts, labelled ``ECO`` and ``REV``, without pre- and re-phaser.

    Parameters
    ----------
    readout
        The gradients and ADC.
    n_echoes
        Number of echoes.
    system
        System limits.
    delta_te
        Echo spacing [s]; None: the shortest.
    sign
        Sign of the first readout.
    phase
        Phase of the ADC [rad], e.g. that of the RF pulse with RF spoiling.

    Returns
    -------
        The readouts and the times of the echoes after the start of the train [s].
    """
    te_delay = fill_delay(delta_te, readout.gx.end + readout.gx_between.end, system, 'The echo spacing')
    adc = readout.adc.replace(phase_offset=phase)
    train = pp.Sequence()
    for echo in range(n_echoes):
        gx_sign = sign * (-1) ** echo
        if echo:
            train += [*wait(te_delay), pp.Block(gx=pp.scale_grad(readout.gx_between, gx_sign))]
        labels = pp.make_label('REV', gx_sign == -1), pp.make_label('ECO', echo)
        train.append(pp.Block(gx=pp.scale_grad(readout.gx, gx_sign), adc=adc, labels=labels))
    first = float(adc.delay + (readout.n_pre_echo + 0.5) * adc.dwell)
    spacing = float(readout.gx.end + readout.gx_between.end) + te_delay
    return train, [first + echo * spacing for echo in range(n_echoes)]


@dataclass(frozen=True)
class SpiralReadout:
    """Spiral arms and the ADC to play with them."""

    arms: list[pp.Block]
    """The gradients, one block per arm, each as long as the longest arm."""
    adc: pp.ADC
    time_to_echo: float
    """Time from the start of an arm block to the k-space center [s]."""


def spiral_readout(
    system: pp.Opts,
    *,
    n_readout: int,
    fov: float,
    undersampling: float,
    oversampling: Literal[1, 2, 4] = 2,
    max_arm_duration: float | None = None,
) -> SpiralReadout:
    """Get the arms of an undersampled variable-density spiral-out readout with rewinders.

    The ``n_readout / undersampling`` arms are rotated evenly around the circle. The FOV at the k-space
    edge, then at the center, shrinks until the spiral of an arm fits into `max_arm_duration`
    (None: `n_readout` gradient raster steps). Fewer arms need a longer duration.
    """
    n_arms = round(n_readout / undersampling)
    scale_center = scale_edge = 1.0
    max_steps = n_readout if max_arm_duration is None else round(max_arm_duration / rasters(system).grad)
    n_steps = math.inf
    while n_steps > max_steps:
        try:
            grad = variable_density_spiral(
                system, n_arms, [fov * scale_center, -fov * (1 - scale_edge)], 0.5 / fov * n_readout
            )
            n_steps = len(grad)
            scale_edge *= 0.95
        except ValueError:
            n_steps = math.inf
            scale_center *= 0.95
            scale_edge = scale_center
        if scale_center < 0.1:
            raise ValueError(
                f'No spiral with {n_arms} arms fits into {max_steps * rasters(system).grad * 1e3:.2f} ms. '
                'Use more arms (less undersampling) or a longer max_arm_duration.'
            )

    adc = pp.make_adc(
        len(grad) * oversampling,
        dwell=rasters(system).grad / oversampling,
        delay=system.adc_dead_time,
        system=system,
    )

    def with_rewinder(channel: str, waveform: np.ndarray) -> pp.ArbitraryGradient:
        spiral = pp.make_arbitrary_grad(channel, torch.as_tensor(waveform), delay=system.adc_dead_time, system=system)
        rewinder = pp.make_extended_trapezoid_area(channel, area=-spiral.area, first=spiral.last, last=0, system=system)
        return pp.make_arbitrary_grad(
            channel,
            torch.cat([spiral.resample(rasters(system).grad), rewinder.resample(rasters(system).grad)]),
            first=0,
            last=0,
            delay=system.adc_dead_time,
            system=system,
        )

    rotations = np.exp(1j * (2 * np.pi / n_arms) * np.arange(n_arms))
    gradients = [(with_rewinder('x', (grad * r).real), with_rewinder('y', (grad * r).imag)) for r in rotations]
    duration = max(max(gx.end, gy.end) for gx, gy in gradients)
    arms = [pp.Block(gx=gx, gy=gy, min_duration=duration) for gx, gy in gradients]
    return SpiralReadout(arms, adc, float(adc.delay + 0.5 * oversampling * adc.dwell))
