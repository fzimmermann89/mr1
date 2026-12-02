# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Radial FLASH: the events and timing of one repetition, and a spoke at any angle."""

import dataclasses
import math
from dataclasses import dataclass

import torch

import mr1.seq as pp
from mr1.library.parts.pulses import slice_selective_pulse
from mr1.library.parts.readouts import LineReadout, line_readout
from mr1.library.parts.timing import echo_time, fill_delay, readout_flat_time, wait


@dataclass(frozen=True)
class RadialFlash:
    """Events and timing of one repetition of a slice-selective radial FLASH; `spoke` assembles one."""

    system: pp.Opts
    rf: pp.RF
    gz: pp.TrapezoidGradient
    gzr: pp.TrapezoidGradient
    readout: LineReadout
    gz_spoil: pp.TrapezoidGradient
    te_delay: float | None
    """Delay between the slice rewinder and the pre-phaser [s]; None: they play together, for the shortest TE."""
    tr_delay: float = 0.0
    te: float = 0.0
    """Echo time [s]."""
    tr: float = 0.0
    """Repetition time [s]."""

    def spoke(
        self,
        angle: float,
        *,
        phase: float = 0.0,
        frequency_offset: float | torch.Tensor = 0.0,
        labels: tuple[pp.Label, ...] | None = (),
    ) -> pp.Sequence:
        """Get one repetition: excitation, a spoke at `angle` in the x-y plane [rad], spoilers.

        Parameters
        ----------
        angle
            Angle of the spoke [rad].
        phase
            Phase of the RF pulse and the ADC [rad], for RF spoiling.
        frequency_offset
            Frequency offset of the RF pulse [Hz], for a slice off the isocenter.
        labels
            Labels of the readout; None: a dummy repetition without ADC.
        """

        def rotated(*events: pp.Event | pp.Label) -> pp.Block:
            return pp.Block.from_events(*pp.rotate(*events, angle=angle, axis='z', system=self.system))

        gx, adc, gx_pre, gx_post = self.readout.gx, self.readout.adc, self.readout.gx_pre, self.readout.gx_post
        excitation = pp.Block(rf=self.rf.replace(phase_offset=phase, freq_offset=frequency_offset), gz=self.gz)
        if self.te_delay is None:
            rewind_and_prephase = pp.Sequence([rotated(gx_pre, self.gzr)])
        else:
            rewind_and_prephase = pp.Sequence([pp.Block(gz=self.gzr)]) + wait(self.te_delay) + [rotated(gx_pre)]
        read = rotated(gx) if labels is None else rotated(gx, adc.replace(phase_offset=phase), *labels)
        spoil = rotated(gx_post, self.gz_spoil)
        return pp.Sequence([excitation]) + rewind_and_prephase + [read, spoil] + wait(self.tr_delay)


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
) -> RadialFlash:
    """Design the events of a radial FLASH repetition: sinc excitation [°], readout line and spoilers.

    With `te` None, the slice rewinder plays together with the readout pre-phaser, for the shortest
    echo time; otherwise it plays before it. `tr` None is the shortest repetition time.
    """
    rf, gz, gzr = slice_selective_pulse(system, math.radians(flip_angle), slice_thickness)
    n_samples = n_readout * oversampling
    flat_time = readout_flat_time(n_samples, 1.0 / (bandwidth_per_pixel * n_samples), system)
    readout = line_readout(system, fov=fov, n_readout=n_readout, flat_time=flat_time, oversampling=oversampling)
    gz_spoil = pp.make_trapezoid('z', area=4 / slice_thickness, duration=0.8e-3, system=system)

    shortest = RadialFlash(system, rf, gz, gzr, readout, gz_spoil, te_delay=None if te is None else 0.0)
    min_te, min_tr = echo_time(shortest.spoke(0.0)), float(shortest.spoke(0.0).duration)
    te_delay = fill_delay(te, min_te, system, 'TE')
    tr_delay = fill_delay(tr, min_tr + te_delay, system, 'TR')
    return dataclasses.replace(
        shortest,
        te_delay=None if te is None else te_delay,
        tr_delay=tr_delay,
        te=min_te + te_delay,
        tr=min_tr + te_delay + tr_delay,
    )
