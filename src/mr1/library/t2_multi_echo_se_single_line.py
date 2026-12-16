# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Gold-standard spin-echo T2 mapping: one echo time per image, one phase encoding line per TR."""

import mr1.seq as pp
from mr1.library.parts.readouts import spin_echo_lines
from mr1.library.parts.system import SYSTEM
from mr1.library.parts.timing import fill_delay, wait
from mr1.seq.events import to_float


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
    if not echo_times:
        raise ValueError('Give at least one echo time.')
    seq = pp.Sequence(system=system)
    played_echo_times = []  # on the block raster
    for contrast, te in enumerate(echo_times):
        lines, played_te = spin_echo_lines(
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
        played_echo_times.append(played_te)
        for line in lines:
            seq += line + wait(fill_delay(tr, line.duration, system, 'TR'))

    seq.definitions.update(
        FOV=[fov, fov, slice_thickness],
        ReconMatrix=(n_readout, n_phase_encoding, 1),
        SliceThickness=slice_thickness,
        TE=[to_float(t) for t in played_echo_times],
        TR=to_float(tr),
    )
    return seq


if __name__ == '__main__':
    seq = t2_multi_echo_se_single_line(n_readout=64, n_phase_encoding=64)
