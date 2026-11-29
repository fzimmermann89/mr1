# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Gold-standard GRE inversion recovery for T1 mapping: one inversion before every phase encoding line."""

import numpy as np

import mr1.seq as pp

from ..components.preparations import inversion_prep
from ..components.pulses import slice_selective_pulse
from ..components.readouts import line_readout
from ..components.system import SYSTEM
from ..components.timing import fill_delay, round_to_raster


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
    inversion, time_since_inversion = inversion_prep(system)

    rf, gz, gzr = slice_selective_pulse(system, 12 * np.pi / 180, slice_thickness)
    gx, adc, gx_pre, gx_post = readout = line_readout(
        system, fov=fov, n_readout=n_readout, flat_time=n_readout * system.grad_raster_time
    )
    gz_spoil = pp.make_trapezoid('z', area=4 / slice_thickness, system=system)

    min_te = float(
        rf.duration / 2 + max(rf.ringdown_time, gz.fall_time) + gzr.end + gx_pre.end + readout.time_to_center
    )
    te_delay = fill_delay(te, min_te, system, 'TE')

    def line(index: int, contrast: int) -> pp.Sequence:
        """Excite, encode and read one phase encoding line, then spoil."""
        gy_pre = pp.make_trapezoid('y', area=(index - n_phase_encoding / 2) / fov, duration=1e-3, system=system)
        part = pp.Sequence(system=system)
        part.add_block(rf, gz)
        part.add_block(gzr)
        part.add_block(pp.make_delay(te_delay))
        part.add_block(gx_pre, gy_pre, pp.make_label('LIN', index), pp.make_label('ECO', contrast))
        part.add_block(gx, adc)
        part.add_block(gx_post, pp.scale_grad(gy_pre, -1), gz_spoil)
        return part

    seq = pp.Sequence(system=system)
    for contrast, ti in enumerate(inversion_times):
        # TI: from the center of the inversion to the center of the excitation
        ti_delay = round_to_raster(ti - time_since_inversion - rf.delay - rf.duration / 2, system.block_duration_raster)
        if ti_delay < 0:
            raise ValueError(f'TI {ti * 1000:.1f} ms is shorter than the inversion with its spoiler.')
        for index in range(n_phase_encoding):
            first = len(seq)
            seq += inversion
            seq.add_block(pp.make_delay(ti_delay))
            seq += line(index, contrast)
            seq.add_block(pp.make_delay(fill_delay(tr, float(seq[first:].duration), system, 'TR')))

    seq.definitions['FOV'] = [fov, fov, slice_thickness]
    seq.definitions['ReconMatrix'] = (n_readout, n_phase_encoding, 1)
    seq.definitions['SliceThickness'] = slice_thickness
    seq.definitions['TE'] = min_te + te_delay
    seq.definitions['TR'] = tr
    seq.definitions['TI'] = list(inversion_times)
    return seq


if __name__ == '__main__':
    sequence = t1_inv_rec_gre_single_line()
    print(sequence, 'timing issues:', sequence.check_timing())
    sequence.write('t1_inv_rec_gre_single_line.seq')
