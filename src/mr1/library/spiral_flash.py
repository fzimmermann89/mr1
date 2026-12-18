# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Variable-density spiral-out FLASH, single or multi-slice."""

import math

import mr1.seq as pp
from mr1.library.parts.pulses import rf_spoiling_phases, slice_selective_pulse
from mr1.library.parts.readouts import noise_scan, spiral_readout
from mr1.library.parts.system import SYSTEM
from mr1.library.parts.timing import fill_delay, wait
from mr1.seq.events import to_float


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
    rf, gz, gzr = slice_selective_pulse(system, math.radians(flip_angle), slice_thickness)
    spiral = spiral_readout(
        system,
        n_readout=n_readout,
        fov=fov,
        undersampling=n_readout / n_spiral_arms,
        oversampling=2,
        max_arm_duration=max_arm_duration,
    )
    spoil = pp.Block(gz=pp.make_trapezoid('z', area=4 / slice_thickness, duration=0.8e-3, system=system))
    dummy = pp.Block(min_duration=spiral.arms[0].duration)  # no gradients and no ADC

    excitation = pp.Sequence([pp.Block(rf=rf, gz=gz), pp.Block(gz=gzr)])
    min_te = excitation.duration - excitation.rf_times().excitation[0] + spiral.time_to_echo
    te_delay = fill_delay(te, min_te, system, 'TE')
    min_tr = excitation.duration + dummy.duration + spoil.duration
    tr_delay = fill_delay(tr, min_tr + te_delay, system, 'TR')

    seq = pp.Sequence(system=system)
    seq += noise_scan(spiral.adc, system)
    phases = rf_spoiling_phases(117)
    for slice_ in range(n_slices):
        slice_offset = gz.amplitude * slice_thickness * (slice_ - (n_slices - 1) / 2)
        for arm in range(-n_dummy_excitations, len(spiral.arms)):
            phase = next(phases)
            excite = pp.Block(rf=rf.replace(phase_offset=phase, freq_offset=slice_offset), gz=gz)
            labels = pp.make_label('LIN', arm), pp.make_label('SLC', slice_)
            adc = spiral.adc.replace(phase_offset=phase)
            read = dummy if arm < 0 else spiral.arms[arm].replace(adc=adc, labels=labels)
            seq += pp.Sequence([excite, excitation[1], *wait(te_delay), read, spoil, *wait(tr_delay)])

    seq.definitions.update(
        FOV=[fov, fov, slice_thickness * n_slices],
        ReconMatrix=(n_readout, n_readout, 1),
        SliceThickness=slice_thickness,
        TE=to_float(min_te + te_delay),
        TR=to_float(min_tr + te_delay + tr_delay),
    )
    return seq


if __name__ == '__main__':
    seq = spiral_flash(
        n_readout=64,
        n_spiral_arms=32,
        n_dummy_excitations=0,
    )
