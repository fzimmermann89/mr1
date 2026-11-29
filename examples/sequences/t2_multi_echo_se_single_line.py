# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Gold-standard spin-echo T2 mapping: one echo time per image, one phase encoding line per TR."""

import mr1.seq as pp

from ..components.readouts import spin_echo_lines
from ..components.system import SYSTEM
from ..components.timing import fill_delay


def t2_multi_echo_se_single_line(
    system: pp.Opts = SYSTEM,
    echo_times: tuple[float, ...] = (0.024, 0.05, 0.1, 0.2, 0.4),
    tr: float = 8,
    fov: float = 128e-3,
    n_readout: int = 128,
    n_phase_encoding: int = 128,
    slice_thickness: float = 8e-3,
) -> pp.Sequence:
    """Create a spin echo with several echo times, the gold standard for T2 mapping.

    One image per echo time; every repetition is one spin-echo phase encoding line.

    Parameters
    ----------
    system
        System limits.
    echo_times
        Echo times [s]; one image each.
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
    seq = pp.Sequence(system=system)
    played_echo_times = list(echo_times)  # on the block raster
    for contrast, te in enumerate(echo_times):
        lines, played_echo_times[contrast] = spin_echo_lines(
            system,
            fov=fov,
            n_readout=n_readout,
            n_phase_encoding=n_phase_encoding,
            slice_thickness=slice_thickness,
            te=te,
            contrast=contrast,
            adc_dwell=20e-6,
            spoiler_duration=0.8e-3,
        )
        for line in lines:
            seq += line
            seq.add_block(pp.make_delay(fill_delay(tr, float(line.duration), system, 'TR')))

    seq.definitions['FOV'] = [fov, fov, slice_thickness]
    seq.definitions['ReconMatrix'] = (n_readout, n_phase_encoding, 1)
    seq.definitions['SliceThickness'] = slice_thickness
    seq.definitions['TE'] = played_echo_times
    seq.definitions['TR'] = tr
    return seq


if __name__ == '__main__':
    sequence = t2_multi_echo_se_single_line()
    print(sequence, 'timing issues:', sequence.check_timing())
    sequence.write('t2_multi_echo_se_single_line.seq')
