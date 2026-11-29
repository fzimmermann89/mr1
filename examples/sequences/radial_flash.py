# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Golden-angle radial FLASH, single or multi-slice."""

import mr1.seq as pp

from ..components.pulses import rf_spoiling_phases
from ..components.radial import radial_flash_kernel, radial_spoke
from ..components.readouts import noise_scan
from ..components.sampling import GOLDEN_ANGLE_HALF_CIRCLE
from ..components.system import SYSTEM


def radial_flash(
    system: pp.Opts = SYSTEM,
    te: float | None = None,
    tr: float | None = None,
    flip_angle: float = 12,
    fov: float = 128e-3,
    n_readout: int = 128,
    n_spokes: int = 128,
    slice_thickness: float = 8e-3,
    n_slices: int = 1,
    bandwidth_per_pixel: float = 800,
    n_dummy_excitations: int = 20,
) -> pp.Sequence:
    """Create an RF-spoiled golden-angle radial FLASH.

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
    n_slices
        Number of slices, acquired one after another.
    bandwidth_per_pixel
        Receiver bandwidth per pixel [Hz].
    n_dummy_excitations
        Number of excitations without ADC before each slice, to reach the steady state.

    Returns
    -------
        The sequence, with the ``FOV``, ``TE`` and ``TR`` definitions.
    """
    oversampling = 2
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
    phases = rf_spoiling_phases(84)
    for slice_ in range(n_slices):
        slice_offset = kernel.gz.amplitude * slice_thickness * (slice_ - (n_slices - 1) / 2)  # [Hz]
        for spoke in range(-n_dummy_excitations, n_spokes):
            dummy = spoke < 0
            seq += radial_spoke(
                kernel,
                0.0 if dummy else GOLDEN_ANGLE_HALF_CIRCLE * spoke,
                system,
                phase=next(phases),
                frequency_offset=slice_offset,
                labels=None if dummy else (pp.make_label('LIN', spoke), pp.make_label('SLC', slice_)),
            )

    seq.definitions['FOV'] = [fov, fov, slice_thickness * n_slices]
    seq.definitions['ReconMatrix'] = (n_readout, n_readout, 1)
    seq.definitions['SliceThickness'] = slice_thickness
    seq.definitions['TE'] = kernel.te
    seq.definitions['TR'] = kernel.tr
    seq.definitions['ReadoutOversamplingFactor'] = oversampling
    return seq


if __name__ == '__main__':
    sequence = radial_flash()
    print(sequence, 'timing issues:', sequence.check_timing())
    sequence.write('radial_flash.seq')
