# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Cardiac MR fingerprinting for T1 and T2: 15 heartbeats of spiral FLASH with varying flip angles.

Every 5 heartbeats: an inversion, no preparation, and T2 preparations with three echo times.
"""

import numpy as np

import mr1.seq as pp

from ..components.preparations import inversion_prep, t2_prep
from ..components.pulses import slice_selective_pulse
from ..components.readouts import noise_scan, spiral_readout
from ..components.system import SYSTEM
from ..components.timing import cardiac_trigger, round_to_raster


def t1_t2_spiral_cmrf(
    system: pp.Opts = SYSTEM,
    t2_prep_echo_times: tuple[float, float, float] = (0.03, 0.05, 0.1),
    tr: float = 10e-3,
    fov: float = 128e-3,
    spiral_undersampling: int = 4,
    n_readout: int = 128,
    slice_thickness: float = 8e-3,
) -> pp.Sequence:
    """Create a cardiac MR fingerprinting sequence for T1 and T2 mapping.

    15 cardiac cycles of spiral FLASH with 47 excitations each and varying flip angles. Every 5 cycles:
    an inversion, no preparation, and T2 preparations with the three echo times.

    Parameters
    ----------
    system
        System limits.
    t2_prep_echo_times
        The three echo times of the T2 preparations [s].
    tr
        Repetition time [s].
    fov
        Field of view in the slice plane [m].
    spiral_undersampling
        Undersampling factor of a single spiral arm.
    n_readout
        Matrix size; also the number of gradient raster steps of a spiral arm.
    slice_thickness
        Slice thickness [m].

    Returns
    -------
        The sequence, with the ``FOV``, ``TE`` and ``TR`` definitions.
    """
    n_heartbeats = 15
    label_time = 1e-5  # a delay block that only sets a label
    max_flip_angles = [12.5, 18.75, 25, 25, 25, 12.5, 18.75, 25, 25.0, 25, 12.5, 18.75, 25, 25, 25]
    # per heartbeat: 16 flip angles ramping up from 4°, then 31 at the maximum
    flip_angles = np.deg2rad(
        np.concatenate([np.concatenate((np.linspace(4, fa, 16), np.full((31,), fa))) for fa in max_flip_angles])
    )
    n_shots_per_heartbeat = flip_angles.size // n_heartbeats
    min_cardiac_trigger_delay = max(t2_prep_echo_times) + 0.05  # the longest T2 preparation and its spoiler

    def excitation(flip_angle: float) -> tuple[pp.RF, pp.TrapezoidGradient, pp.TrapezoidGradient]:
        return slice_selective_pulse(system, flip_angle, slice_thickness, duration=0.8e-3, time_bw_product=8)

    rf, gz, gzr = excitation(np.pi)  # for the timing: the excitations differ only in amplitude
    arms, adc, time_to_echo = spiral_readout(
        system, n_readout=n_readout, fov=fov, undersampling=spiral_undersampling, oversampling=2
    )
    gz_spoil = pp.make_trapezoid('z', area=4 / slice_thickness - gz.area / 2, system=system)
    excitation_center = rf.delay + rf.duration / 2
    te = round_to_raster(max(rf.end, gz.end) - excitation_center + gzr.end + time_to_echo, system.grad_raster_time)
    min_tr = round_to_raster(
        max(rf.end, gz.end) + gzr.end + arms[0].duration + gz_spoil.end + label_time, system.grad_raster_time
    )
    tr_delay = round_to_raster(tr - min_tr + label_time, system.grad_raster_time)
    if tr_delay < 0:
        raise ValueError(f'TR must be at least {min_tr * 1000:.3f} ms.')
    soft_delay = pp.make_soft_delay(
        'trig_delay', offset=-min_cardiac_trigger_delay, factor=1.0, default_duration=0.5 - min_cardiac_trigger_delay
    )
    inversion, time_since_inversion = inversion_prep(system)
    preparations = [inversion, pp.Sequence()] + [t2_prep(system, echo_time) for echo_time in t2_prep_echo_times]

    seq = pp.Sequence(system=system)
    seq += noise_scan(adc, system)
    seq.add_block(pp.make_delay(label_time), pp.make_label('LIN', 0))
    golden_angle = 2 * np.pi * (1 - 2 / (1 + np.sqrt(5)))
    arm_angles = 2 * np.pi / len(arms) * np.arange(len(arms))
    shot = 0
    for heartbeat in range(n_heartbeats):
        prep = preparations[heartbeat % 5]
        seq += cardiac_trigger(min_cardiac_trigger_delay - float(prep.duration), soft_delay)
        seq += prep
        for _ in range(n_shots_per_heartbeat):
            arm = int(np.argmin(np.abs(arm_angles - (shot * golden_angle) % (2 * np.pi))))  # the closest arm
            rf, gz, gzr = excitation(flip_angles[shot])
            seq.add_block(rf, gz)
            seq.add_block(gzr)
            seq.add_block(arms[arm], adc)
            seq.add_block(gz_spoil)
            seq.add_block(pp.make_delay(tr_delay), pp.make_label('LIN', 1, 'INC'))
            shot += 1

    seq.definitions['Name'] = 'cMRF_spiral'
    seq.definitions['FOV'] = [fov, fov, slice_thickness]
    seq.definitions['TE'] = te
    seq.definitions['TI'] = time_since_inversion
    seq.definitions['TR'] = tr
    seq.definitions['t2prep_te'] = [0, 0, *t2_prep_echo_times]
    seq.definitions['t1prep_ti'] = [time_since_inversion, 0, 0, 0, 0]
    seq.definitions['slice_thickness'] = slice_thickness
    seq.definitions['sampling_scheme'] = 'spiral'
    seq.definitions['number_of_readouts'] = int(n_readout)
    return seq


if __name__ == '__main__':
    sequence = t1_t2_spiral_cmrf()
    print(sequence, 'timing issues:', sequence.check_timing())
    sequence.write('t1_t2_spiral_cmrf.seq')
