# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Gold-standard spin-echo T1rho mapping: a spin-lock preparation before every phase encoding line."""

import mr1.seq as pp
from mr1.library.parts.preparations import t1rho_prep
from mr1.library.parts.readouts import spin_echo_lines
from mr1.library.parts.system import SYSTEM
from mr1.library.parts.timing import fill_delay, wait
from mr1.seq.events import to_float
from mr1.seq.system import round_to_raster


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
        Spin lock times [s], rounded to the block raster; one image each. 0: no preparation.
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
    if not spin_lock_times:
        raise ValueError('Give at least one spin-lock time.')
    spin_lock_times = tuple(round_to_raster(t, system.block_duration_raster) for t in spin_lock_times)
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
            repetition = prep + line
            seq += repetition + wait(fill_delay(tr, repetition.duration, system, 'TR'))

    seq.definitions.update(
        FOV=[fov, fov, slice_thickness],
        ReconMatrix=(n_readout, n_phase_encoding, 1),
        SliceThickness=slice_thickness,
        TE=to_float(echo_time),
        TR=to_float(tr),
        TSL=list(spin_lock_times),
    )
    return seq


if __name__ == '__main__':
    seq = t1rho_se_single_line(n_readout=64, n_phase_encoding=64)
