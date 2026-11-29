# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Variable-density spiral-out FLASH, single or multi-slice."""

import numpy as np

import mr1.seq as pp

from ..components.pulses import rf_spoiling_phases, slice_selective_pulse
from ..components.readouts import noise_scan, spiral_readout
from ..components.system import SYSTEM
from ..components.timing import fill_delay


def spiral_flash(
    system: pp.Opts = SYSTEM,
    te: float | None = None,
    tr: float | None = None,
    flip_angle: float = 12,
    fov: float = 128e-3,
    n_readout: int = 128,
    n_spiral_arms: int = 128,
    slice_thickness: float = 8e-3,
    n_slices: int = 1,
    n_dummy_excitations: int = 20,
    max_arm_duration: float | None = None,
) -> pp.Sequence:
    """Create an RF-spoiled FLASH with variable-density spiral-out readouts.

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
        Matrix size; also the number of gradient raster steps of a spiral arm.
    n_spiral_arms
        Number of spiral arms, rotated evenly around the circle.
    slice_thickness
        Slice thickness [m].
    n_slices
        Number of slices, acquired one after another.
    n_dummy_excitations
        Number of excitations without ADC before each slice, to reach the steady state.
    max_arm_duration
        Longest spiral arm without rewinder [s]; None: `n_readout` gradient raster steps. Few arms need more.

    Returns
    -------
        The sequence, with the ``FOV``, ``TE`` and ``TR`` definitions.
    """
    rf, gz, gzr = slice_selective_pulse(system, flip_angle / 180 * np.pi, slice_thickness)
    arms, adc, time_to_echo = spiral_readout(
        system,
        n_readout=n_readout,
        fov=fov,
        undersampling=n_readout / n_spiral_arms,
        oversampling=2,
        max_arm_duration=max_arm_duration,
    )
    gz_spoil = pp.make_trapezoid('z', area=4 / slice_thickness, duration=0.8e-3, system=system)

    min_te = float(rf.duration / 2 + max(rf.ringdown_time, gz.fall_time) + gzr.end + time_to_echo)
    te_delay = fill_delay(te, min_te, system, 'TE')
    min_tr = float(max(rf.end, gz.end) + gzr.end + arms[0].duration + gz_spoil.end)
    tr_delay = fill_delay(tr, min_tr + te_delay, system, 'TR')

    seq = pp.Sequence(system=system)
    seq += noise_scan(adc, system)
    phases = rf_spoiling_phases(117)
    for slice_ in range(n_slices):
        for arm in range(-n_dummy_excitations, len(arms)):
            phase = next(phases)
            slice_offset = gz.amplitude * slice_thickness * (slice_ - (n_slices - 1) / 2)
            seq.add_block(rf.replace(phase_offset=phase, freq_offset=slice_offset), gz)
            seq.add_block(gzr)
            if te_delay > 0:
                seq.add_block(pp.make_delay(te_delay))
            if arm >= 0:
                seq.add_block(
                    arms[arm], adc.replace(phase_offset=phase), pp.make_label('LIN', arm), pp.make_label('SLC', slice_)
                )
            else:
                seq.add_block(pp.make_delay(arms[0].duration))
            seq.add_block(gz_spoil)
            if tr_delay > 0:
                seq.add_block(pp.make_delay(tr_delay))

    seq.definitions['FOV'] = [fov, fov, slice_thickness * n_slices]
    seq.definitions['ReconMatrix'] = (n_readout, n_readout, 1)
    seq.definitions['SliceThickness'] = slice_thickness
    seq.definitions['TE'] = min_te + te_delay
    seq.definitions['TR'] = min_tr + te_delay + tr_delay
    return seq


if __name__ == '__main__':
    sequence = spiral_flash()
    print(sequence, 'timing issues:', sequence.check_timing())
    sequence.write('spiral_flash.seq')
