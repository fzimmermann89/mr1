# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Readouts: spin-echo lines, multi-echo trains, EPI and spiral arms, and noise scans.

A readout that spans several blocks is a `mr1.seq.Sequence` to add with ``seq += readout``.
"""

from typing import Literal, NamedTuple

import numpy as np
import torch

import mr1.seq as pp

from .pulses import slice_selective_pulse
from .sampling import variable_density_spiral
from .timing import fill_delay, readout_flat_time, round_to_raster


def noise_scan(adc: pp.ADC, system: pp.Opts, partition_label: str = 'SLC') -> pp.Sequence:
    """Get an ADC without RF for a noise measurement, labelled ``NOISE``."""
    scan = pp.Sequence(system=system)
    scan.add_block(pp.make_label('LIN', 0), pp.make_label(partition_label, 0))
    scan.add_block(adc, pp.make_label('NOISE', True))
    scan.add_block(pp.make_label('NOISE', False))
    scan.add_block(pp.make_delay(system.rf_dead_time))
    return scan


class LineReadout(NamedTuple):
    """Gradients and ADC that read one straight k-space line through the center."""

    gx: pp.TrapezoidGradient
    adc: pp.ADC
    gx_pre: pp.TrapezoidGradient
    gx_post: pp.TrapezoidGradient
    """Rewinder: after it, the readout moment is zero."""

    @property
    def time_to_center(self) -> torch.Tensor:
        """Time from the start of the readout gradient to the k-space center sample [s]."""
        return self.gx.delay + self.gx.rise_time + (self.adc.num_samples // 2 + 0.5) * self.adc.dwell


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

    Returns
    -------
        The lines and the echo time [s]: `te` on the block raster, or the shortest one for `te` None.
    """
    rf90, gz90, _ = slice_selective_pulse(system, 90 / 180 * np.pi, slice_thickness)
    gz90_reph = pp.make_trapezoid('z', area=-gz90.area / 2, duration=1e-3, system=system)
    rf180, gz180, _ = slice_selective_pulse(
        system, 180 / 180 * np.pi, slice_thickness, duration=2.56e-3, phase_offset=np.pi / 2, use='refocusing'
    )
    flat_time = n_readout * (system.grad_raster_time if adc_dwell is None else adc_dwell)
    gx, adc, gx_pre, gx_post = readout = line_readout(system, fov=fov, n_readout=n_readout, flat_time=flat_time)
    gz_spoil = pp.make_trapezoid('z', area=4 / slice_thickness, duration=spoiler_duration, system=system)

    # without delays: from the center of the excitation to the center of the refocusing, and on to the k-space center
    excitation_to_refocusing = float(
        rf90.duration / 2
        + max(rf90.ringdown_time, gz90.fall_time)
        + gz90_reph.end
        + gz_spoil.end
        + rf180.delay
        + rf180.duration / 2
    )
    refocusing_to_center = float(
        rf180.duration / 2
        + max(rf180.ringdown_time, gz180.fall_time)
        + gz_spoil.end
        + gx_pre.end
        + readout.time_to_center
    )
    min_te = 2 * max(excitation_to_refocusing, refocusing_to_center)
    delay1 = fill_delay((te or min_te) / 2, excitation_to_refocusing, system, 'TE / 2')
    delay2 = fill_delay((te or min_te) / 2, refocusing_to_center, system, 'TE / 2')

    lines = []
    for index in range(n_phase_encoding):
        gy_pre = pp.make_trapezoid('y', area=(index - n_phase_encoding / 2) / fov, duration=1e-3, system=system)
        line = pp.Sequence(system=system)
        line.add_block(rf90, gz90)
        line.add_block(gz90_reph)
        if delay1 > 0:
            line.add_block(pp.make_delay(delay1))
        line.add_block(gz_spoil)
        line.add_block(rf180, gz180)
        line.add_block(gz_spoil)
        if delay2 > 0:
            line.add_block(pp.make_delay(delay2))
        line.add_block(gx_pre, gy_pre, pp.make_label('LIN', index), pp.make_label('ECO', contrast))
        line.add_block(gx, adc)
        line.add_block(gx_post, pp.scale_grad(gy_pre, -1), gz_spoil)
        lines.append(line)
    return lines, excitation_to_refocusing + delay1 + refocusing_to_center + delay2


class MultiEchoReadout(NamedTuple):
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

    @property
    def time_to_echo(self) -> torch.Tensor:
        """Time from the start of the first readout gradient to the echo [s]."""
        return self.gx.delay + self.gx.rise_time + (self.n_pre_echo + 0.5) * self.adc.dwell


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
    min_delta_te = float(readout.gx.end + readout.gx_between.end)
    te_delay = fill_delay(delta_te, min_delta_te, system, 'The echo spacing')
    adc = readout.adc.replace(phase_offset=phase)
    train = pp.Sequence(system=system)
    echo_times = []
    start = 0.0
    for echo in range(n_echoes):
        first = len(train)
        gx_sign = sign * (-1) ** echo
        train.add_block(
            pp.scale_grad(readout.gx, gx_sign), adc, pp.make_label('REV', gx_sign == -1), pp.make_label('ECO', echo)
        )
        echo_times.append(float(start + adc.delay + readout.n_pre_echo * adc.dwell + adc.dwell / 2))
        if echo < n_echoes - 1:
            if te_delay > 0:
                train.add_block(pp.make_delay(te_delay))
            train.add_block(pp.scale_grad(readout.gx_between, -gx_sign))
        start += float(train[first:].duration)
    return train, echo_times


def spiral_readout(
    system: pp.Opts,
    *,
    n_readout: int,
    fov: float,
    undersampling: float,
    oversampling: Literal[1, 2, 4] = 2,
    max_arm_duration: float | None = None,
) -> tuple[pp.Sequence, pp.ADC, float]:
    """Get the arms of an undersampled variable-density spiral-out readout with rewinders.

    The ``n_readout / undersampling`` arms are rotated evenly around the circle. The FOV at the k-space
    edge, then at the center, shrinks until the spiral of an arm fits into `max_arm_duration`
    (None: `n_readout` gradient raster steps). Fewer arms need a longer duration.

    Returns
    -------
        The gradients, one block per arm, each as long as the longest arm; the ADC to play with them;
        and the time from the start of a block to the k-space center [s].
    """
    n_arms = int(np.round(n_readout / undersampling))
    scale_center = scale_edge = 1.0
    max_steps = n_readout if max_arm_duration is None else round(max_arm_duration / system.grad_raster_time)
    n_steps = np.inf
    while n_steps > max_steps:
        try:
            grad = variable_density_spiral(
                system, n_arms, [fov * scale_center, -fov * (1 - scale_edge)], 0.5 / fov * n_readout
            )
            n_steps = len(grad)
            scale_edge *= 0.95
        except ValueError:
            n_steps = np.inf
            scale_center *= 0.95
            scale_edge = scale_center
        if scale_center < 0.1:
            raise ValueError(
                f'No spiral with {n_arms} arms fits into {max_steps * system.grad_raster_time * 1e3:.2f} ms. '
                'Use more arms (less undersampling) or a longer max_arm_duration.'
            )

    adc = pp.make_adc(
        len(grad) * oversampling,
        dwell=system.grad_raster_time / oversampling,
        delay=system.adc_dead_time,
        system=system,
    )

    def with_rewinder(channel: str, waveform: np.ndarray) -> pp.ArbitraryGradient:
        spiral = pp.make_arbitrary_grad(channel, torch.as_tensor(waveform), delay=system.adc_dead_time, system=system)
        rewinder = pp.make_extended_trapezoid_area(channel, area=-spiral.area, first=spiral.last, last=0, system=system)
        return pp.make_arbitrary_grad(
            channel,
            torch.cat([spiral.raster_waveform, rewinder.raster_waveform]),
            first=0,
            last=0,
            delay=system.adc_dead_time,
            system=system,
        )

    rotations = np.exp(1j * (2 * np.pi / n_arms) * np.arange(n_arms))
    arms = [(with_rewinder('x', (grad * r).real), with_rewinder('y', (grad * r).imag)) for r in rotations]
    duration = max(max(gx.end, gy.end) for gx, gy in arms)
    gradients = pp.Sequence(system=system)
    for gx, gy in arms:
        gradients.add_block(gx, gy, pp.make_delay(duration))
    return gradients, adc, float(adc.delay + 0.5 * oversampling * adc.dwell)
