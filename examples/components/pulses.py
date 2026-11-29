# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Slice-selective excitation and RF spoiling."""

from collections.abc import Iterator
from typing import Literal

import numpy as np

import mr1.seq as pp


def slice_selective_pulse(
    system: pp.Opts,
    flip_angle: float,
    slice_thickness: float,
    *,
    duration: float = 1.28e-3,
    time_bw_product: float = 4,
    phase_offset: float = 0.0,
    use: Literal['excitation', 'refocusing'] = 'excitation',
) -> tuple[pp.RF, pp.TrapezoidGradient, pp.TrapezoidGradient]:
    """Get a slice-selective sinc pulse [rad] after the RF dead time: the pulse, the slice gradient and its rewinder."""
    return pp.make_sinc_pulse(
        flip_angle,
        duration=duration,
        slice_thickness=slice_thickness,
        apodization=0.5,
        time_bw_product=time_bw_product,
        phase_offset=phase_offset,
        delay=system.rf_dead_time,
        system=system,
        return_gz=True,
        use=use,
    )


def rf_spoiling_phases(increment: float) -> Iterator[float]:
    """Generate the RF phases of quadratic RF spoiling [rad], starting at 0, for a phase increment [°]."""
    phase = phase_increment = 0.0
    while True:
        yield phase / 180 * np.pi
        phase_increment = divmod(phase_increment + increment, 360.0)[1]
        phase = divmod(phase + phase_increment, 360.0)[1]
