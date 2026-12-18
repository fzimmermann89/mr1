# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Gold-standard spin-echo inversion recovery for T1 mapping: one inversion before every phase encoding line."""

import mr1.seq as pp
from mr1.library.parts.preparations import inversion_prep
from mr1.library.parts.readouts import spin_echo_lines
from mr1.library.parts.system import SYSTEM
from mr1.library.parts.timing import fill_delay, wait
from mr1.seq.events import to_float
from mr1.seq.system import round_to_raster


def t1_inv_rec_se_single_line(
    system: pp.Opts = SYSTEM,
    inversion_times: tuple[float, ...] = (0.025, 0.050, 0.3, 0.6, 1.2, 2.4, 4.8),
    te: float | None = None,
    tr: float = 8,
    fov: float = 128e-3,
    n_readout: int = 128,
    n_phase_encoding: int = 128,
    slice_thickness: float = 8e-3,
) -> pp.Sequence:
    """Create a spin-echo inversion recovery, the gold standard for T1 mapping.

    Every repetition is an adiabatic inversion, the inversion time and one spin-echo phase encoding line.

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
    seq = pp.Sequence(system=system)
    for contrast, ti in enumerate(inversion_times):
        lines, echo_time = spin_echo_lines(
            system,
            fov=fov,
            n_readout=n_readout,
            n_phase_encoding=n_phase_encoding,
            slice_thickness=slice_thickness,
            te=te,
            contrast=contrast,
            spoiler_duration=0.8e-3,
        )
        # TI: from the center of the inversion to the center of the excitation
        excitation_center = lines[0].rf_times().excitation[0]
        ti_delay = round_to_raster(ti - time_since_inversion - excitation_center, system.block_duration_raster)
        if ti_delay < 0:
            raise ValueError(f'TI {ti * 1000:.1f} ms is shorter than the inversion with its spoiler.')
        for line in lines:
            repetition = inversion + wait(ti_delay) + line
            seq += repetition + wait(fill_delay(tr, repetition.duration, system, 'TR'))

    seq.definitions.update(
        FOV=[fov, fov, slice_thickness],
        ReconMatrix=(n_readout, n_phase_encoding, 1),
        SliceThickness=slice_thickness,
        TE=to_float(echo_time),
        TR=to_float(tr),
        TI=list(inversion_times),
    )
    return seq


if __name__ == '__main__':
    seq = t1_inv_rec_se_single_line(n_readout=64, n_phase_encoding=64)
