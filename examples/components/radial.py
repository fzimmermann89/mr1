# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Radial FLASH: the events and timing of one repetition, and a spoke at any angle."""

from typing import NamedTuple

import numpy as np
import torch

import mr1.seq as pp

from .pulses import slice_selective_pulse
from .readouts import LineReadout, line_readout
from .timing import fill_delay, readout_flat_time


class RadialFlashKernel(NamedTuple):
    """Events and timing of one repetition of a slice-selective radial FLASH."""

    rf: pp.RF
    gz: pp.TrapezoidGradient
    gzr: pp.TrapezoidGradient
    readout: LineReadout
    gz_spoil: pp.TrapezoidGradient
    te_delay: float | None
    """Delay between the slice rewinder and the pre-phaser [s]; None: they play together, for the shortest TE."""
    tr_delay: float
    te: float
    """Echo time [s]."""
    tr: float
    """Repetition time [s]."""


def radial_flash_kernel(
    system: pp.Opts,
    *,
    flip_angle: float,
    slice_thickness: float,
    fov: float,
    n_readout: int,
    bandwidth_per_pixel: float,
    te: float | None = None,
    tr: float | None = None,
    oversampling: int = 2,
) -> RadialFlashKernel:
    """Design the events of a radial FLASH repetition: sinc excitation [°], readout line and spoilers.

    With `te` None, the slice rewinder plays together with the readout pre-phaser, for the shortest
    echo time; otherwise it plays before it. `tr` None is the shortest repetition time.
    """
    rf, gz, gzr = slice_selective_pulse(system, flip_angle / 180 * np.pi, slice_thickness)
    n_samples = n_readout * oversampling
    flat_time = readout_flat_time(n_samples, 1.0 / (bandwidth_per_pixel * n_samples), system)
    readout = line_readout(system, fov=fov, n_readout=n_readout, flat_time=flat_time, oversampling=oversampling)
    gz_spoil = pp.make_trapezoid('z', area=4 / slice_thickness, duration=0.8e-3, system=system)

    rewinder_and_pre = max(gzr.end, readout.gx_pre.end) if te is None else gzr.end + readout.gx_pre.end
    min_te = float(rf.duration / 2 + max(rf.ringdown_time, gz.fall_time) + rewinder_and_pre + readout.time_to_center)
    te_delay = fill_delay(te, min_te, system, 'TE')
    min_tr = float(max(rf.end, gz.end) + rewinder_and_pre + readout.gx.end + max(gz_spoil.end, readout.gx_post.end))
    tr_delay = fill_delay(tr, min_tr + te_delay, system, 'TR')
    return RadialFlashKernel(
        rf,
        gz,
        gzr,
        readout,
        gz_spoil,
        te_delay=None if te is None else te_delay,
        tr_delay=tr_delay,
        te=min_te + te_delay,
        tr=min_tr + te_delay + tr_delay,
    )


def radial_spoke(
    kernel: RadialFlashKernel,
    angle: float,
    system: pp.Opts,
    *,
    phase: float = 0.0,
    frequency_offset: float | torch.Tensor = 0.0,
    labels: tuple[pp.Label, ...] | None = (),
) -> pp.Sequence:
    """Get one repetition: excitation, a spoke at `angle` in the x-y plane [rad], spoilers.

    Parameters
    ----------
    kernel
        The events and timing.
    angle
        Angle of the spoke [rad].
    system
        System limits.
    phase
        Phase of the RF pulse and the ADC [rad], for RF spoiling.
    frequency_offset
        Frequency offset of the RF pulse [Hz], for a slice off the isocenter.
    labels
        Labels of the readout; None: a dummy repetition without ADC.
    """
    rf, gz, gzr, gz_spoil = kernel.rf, kernel.gz, kernel.gzr, kernel.gz_spoil
    gx, adc, gx_pre, gx_post = kernel.readout
    spoke = pp.Sequence(system=system)
    spoke.add_block(rf.replace(phase_offset=phase, freq_offset=frequency_offset), gz)
    if kernel.te_delay is None:
        spoke.add_block(*pp.rotate(gx_pre, gzr, angle=angle, axis='z', system=system))
    else:
        spoke.add_block(gzr)
        if kernel.te_delay > 0:
            spoke.add_block(pp.make_delay(kernel.te_delay))
        spoke.add_block(*pp.rotate(gx_pre, angle=angle, axis='z', system=system))
    if labels is None:
        spoke.add_block(*pp.rotate(gx, angle=angle, axis='z', system=system))
    else:
        spoke.add_block(*pp.rotate(gx, adc.replace(phase_offset=phase), angle=angle, axis='z', system=system), *labels)
    spoke.add_block(*pp.rotate(gx_post, gz_spoil, angle=angle, axis='z', system=system))
    if kernel.tr_delay > 0:
        spoke.add_block(pp.make_delay(kernel.tr_delay))
    return spoke
