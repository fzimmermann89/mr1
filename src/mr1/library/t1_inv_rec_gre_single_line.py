# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Gold-standard GRE inversion recovery for T1 mapping: one inversion before every phase encoding line."""

import math

import mr1.seq as pp
from mr1.library.parts.preparations import inversion_prep
from mr1.library.parts.pulses import slice_selective_pulse
from mr1.library.parts.readouts import line_readout
from mr1.library.parts.system import SYSTEM, rasters
from mr1.library.parts.timing import echo_time, fill_delay, wait
from mr1.seq.events import to_float
from mr1.seq.system import round_to_raster


def t1_inv_rec_gre_single_line(
    system: pp.Opts = SYSTEM,
    inversion_times: tuple[float, ...] = (0.025, 0.050, 0.3, 0.6, 1.2, 2.4, 4.8),
    te: float | None = None,
    tr: float = 8,
    fov: float = 128e-3,
    n_readout: int = 128,
    n_phase_encoding: int = 128,
    slice_thickness: float = 8e-3,
) -> pp.Sequence:
    """Create a gradient-echo inversion recovery, the gold standard for T1 mapping.

    Every repetition is an adiabatic inversion, the inversion time and one phase encoding line.

    Parameters
    ----------
    system
        System limits.
    inversion_times
        Inversion times, from the center of the inversion pulse to the center of the excitation [s]; one image each.
    te
        Echo time [s]; None: the shortest.
    tr
        Repetition time [s]: one phase encoding line per repetition.
    fov
        Field of view in the slice plane [m].
    n_readout
        Number of readout samples.
    n_phase_encoding
        Number of phase encoding lines.
    slice_thickness
        Slice thickness [m].

    Returns
    -------
        The sequence, with the ``FOV``, ``TE`` and ``TR`` definitions.
    """
    if not inversion_times:
        raise ValueError('Give at least one inversion time.')
    inversion, time_since_inversion = inversion_prep(system)

    rf, gz, gzr = slice_selective_pulse(system, math.radians(12), slice_thickness)
    readout = line_readout(system, fov=fov, n_readout=n_readout, flat_time=n_readout * rasters(system).grad)
    gz_spoil = pp.make_trapezoid('z', area=4 / slice_thickness, system=system)
    excitation = pp.Sequence([pp.Block(rf=rf, gz=gz), pp.Block(gz=gzr)])

    def line(index: int, contrast: int) -> pp.Sequence:
        """Encode and read one phase encoding line, then spoil."""
        gy_pre = pp.make_trapezoid('y', area=(index - n_phase_encoding / 2) / fov, duration=1e-3, system=system)
        return readout.line(gy_pre, gz_spoil, (pp.make_label('LIN', index), pp.make_label('ECO', contrast)))

    min_te = echo_time(excitation + line(0, 0))
    te_delay = fill_delay(te, min_te, system, 'TE')
    excitation += wait(te_delay)
    excitation_center = excitation.rf_times().excitation[0]

    seq = pp.Sequence(system=system)
    for contrast, ti in enumerate(inversion_times):
        # TI: from the center of the inversion to the center of the excitation
        ti_delay = round_to_raster(ti - time_since_inversion - excitation_center, system.block_duration_raster)
        if ti_delay < 0:
            raise ValueError(f'TI {ti * 1000:.1f} ms is shorter than the inversion with its spoiler.')
        for index in range(n_phase_encoding):
            repetition = inversion + wait(ti_delay) + excitation + line(index, contrast)
            seq += repetition + wait(fill_delay(tr, repetition.duration, system, 'TR'))

    seq.definitions.update(
        FOV=[fov, fov, slice_thickness],
        ReconMatrix=(n_readout, n_phase_encoding, 1),
        SliceThickness=slice_thickness,
        TE=to_float(min_te + te_delay),
        TR=to_float(tr),
        TI=list(inversion_times),
    )
    return seq


if __name__ == '__main__':
    seq = t1_inv_rec_gre_single_line(n_readout=64, n_phase_encoding=64)
