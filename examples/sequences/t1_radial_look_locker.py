# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Golden-angle radial Look-Locker for T1 mapping: one inversion, then a continuous FLASH readout."""

import mr1.seq as pp

from ..components.preparations import inversion_prep
from ..components.pulses import rf_spoiling_phases
from ..components.radial import radial_flash_kernel, radial_spoke
from ..components.readouts import noise_scan
from ..components.sampling import GOLDEN_ANGLE_HALF_CIRCLE
from ..components.system import SYSTEM


def t1_radial_look_locker(
    system: pp.Opts = SYSTEM,
    te: float | None = None,
    tr: float | None = None,
    flip_angle: float = 9,
    fov: float = 128e-3,
    n_readout: int = 128,
    n_spokes: int = 400,
    slice_thickness: float = 8e-3,
    bandwidth_per_pixel: float = 800,
) -> pp.Sequence:
    """Create a golden-angle radial Look-Locker sequence for T1 mapping.

    One adiabatic inversion, followed by a continuous RF-spoiled radial FLASH readout.

    Parameters
    ----------
    system
        System limits.
    te
        Echo time [s]; None: the shortest.
    tr
        Repetition time [s]; None: the shortest.
    flip_angle
        Flip angle of the excitation [°].
    fov
        Field of view in the slice plane [m].
    n_readout
        Matrix size along the readout; the readout is oversampled by 2.
    n_spokes
        Number of spokes.
    slice_thickness
        Slice thickness [m].
    bandwidth_per_pixel
        Receiver bandwidth per pixel [Hz].

    Returns
    -------
        The sequence, with the ``FOV``, ``TE`` and ``TR`` definitions.
    """
    oversampling = 2
    inversion, time_since_inversion = inversion_prep(system, rf_duration=12e-3)
    kernel = radial_flash_kernel(
        system,
        flip_angle=flip_angle,
        slice_thickness=slice_thickness,
        fov=fov,
        n_readout=n_readout,
        bandwidth_per_pixel=bandwidth_per_pixel,
        te=te,
        tr=tr,
        oversampling=oversampling,
    )

    seq = pp.Sequence(system=system)
    seq += noise_scan(kernel.readout.adc, system)
    seq += inversion
    phases = rf_spoiling_phases(84)
    for spoke in range(n_spokes):
        angle = GOLDEN_ANGLE_HALF_CIRCLE * (spoke + 1)
        seq += radial_spoke(kernel, angle, system, phase=next(phases), labels=(pp.make_label('LIN', spoke),))

    seq.definitions['FOV'] = [fov, fov, slice_thickness]
    seq.definitions['ReconMatrix'] = (n_readout, n_readout, 1)
    seq.definitions['SliceThickness'] = slice_thickness
    seq.definitions['TE'] = kernel.te
    seq.definitions['TR'] = kernel.tr
    # from the center of the inversion to the center of the first excitation
    seq.definitions['TI'] = float(time_since_inversion + kernel.rf.duration / 2 + kernel.rf.delay)
    seq.definitions['ReadoutOversamplingFactor'] = oversampling
    return seq


if __name__ == '__main__':
    sequence = t1_radial_look_locker()
    print(sequence, 'timing issues:', sequence.check_timing())
    sequence.write('t1_radial_look_locker.seq')
