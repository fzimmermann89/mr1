# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Gold-standard spin-echo T1rho mapping: a spin-lock preparation before every phase encoding line."""

import mr1.seq as pp

from ..components.preparations import t1rho_prep
from ..components.readouts import spin_echo_lines
from ..components.system import SYSTEM
from ..components.timing import fill_delay


def t1rho_se_single_line(
    system: pp.Opts = SYSTEM,
    spin_lock_times: tuple[float, ...] = (0.025, 0.050, 0.1),
    te: float | None = None,
    tr: float = 8,
    fov: float = 128e-3,
    n_readout: int = 128,
    n_phase_encoding: int = 128,
    slice_thickness: float = 8e-3,
) -> pp.Sequence:
    """Create a spin-lock prepared spin echo, the gold standard for T1rho mapping.

    Every repetition is a spin-lock preparation and one spin-echo phase encoding line.

    Parameters
    ----------
    system
        System limits.
    spin_lock_times
        Spin lock times [s]; one image each. 0: no preparation.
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
    seq = pp.Sequence(system=system)
    for contrast, spin_lock_time in enumerate(spin_lock_times):
        prep = t1rho_prep(system, spin_lock_time) if spin_lock_time > 0 else pp.Sequence()
        lines, echo_time = spin_echo_lines(
            system,
            fov=fov,
            n_readout=n_readout,
            n_phase_encoding=n_phase_encoding,
            slice_thickness=slice_thickness,
            te=te,
            contrast=contrast,
        )
        for line in lines:
            first = len(seq)
            seq += prep
            seq += line
            seq.add_block(pp.make_delay(fill_delay(tr, float(seq[first:].duration), system, 'TR')))

    seq.definitions['FOV'] = [fov, fov, slice_thickness]
    seq.definitions['ReconMatrix'] = (n_readout, n_phase_encoding, 1)
    seq.definitions['SliceThickness'] = slice_thickness
    seq.definitions['TE'] = echo_time
    seq.definitions['TR'] = tr
    seq.definitions['TSL'] = list(spin_lock_times)
    return seq


if __name__ == '__main__':
    sequence = t1rho_se_single_line()
    print(sequence, 'timing issues:', sequence.check_timing())
    sequence.write('t1rho_se_single_line.seq')
