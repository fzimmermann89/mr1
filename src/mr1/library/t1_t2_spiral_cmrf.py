# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Cardiac MR fingerprinting for T1 and T2: 15 heartbeats of spiral FLASH with varying flip angles.

Every 5 heartbeats: an inversion, no preparation, and T2 preparations with three echo times.
"""

import math

import numpy as np

import mr1.seq as pp
from mr1.library.parts.preparations import inversion_prep, t2_prep
from mr1.library.parts.pulses import slice_selective_pulse
from mr1.library.parts.readouts import noise_scan, spiral_readout
from mr1.library.parts.system import SYSTEM
from mr1.library.parts.timing import cardiac_trigger
from mr1.seq.events import to_float
from mr1.seq.system import round_to_raster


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
    # the longest T2 preparation and its spoiler, on the block raster
    min_cardiac_trigger_delay = round_to_raster(max(t2_prep_echo_times) + 0.05, system.block_duration_raster, 'ceil')

    # 180°, scaled to the flip angle of each shot
    rf, gz, gzr = slice_selective_pulse(system, math.pi, slice_thickness, duration=0.8e-3, time_bw_product=8)
    spiral = spiral_readout(system, n_readout=n_readout, fov=fov, undersampling=spiral_undersampling, oversampling=2)
    spoil = pp.Block(gz=pp.make_trapezoid('z', area=4 / slice_thickness - gz.area / 2, system=system))
    excitation = pp.Sequence([pp.Block(rf=rf, gz=gz), pp.Block(gz=gzr)])
    te = round_to_raster(
        excitation.duration - excitation.rf_times().excitation[0] + spiral.time_to_echo, system.grad_raster_time
    )
    min_tr = round_to_raster(
        excitation.duration + spiral.arms[0].duration + spoil.duration + label_time, system.grad_raster_time
    )
    tr_delay = round_to_raster(tr - min_tr + label_time, system.grad_raster_time)
    if tr_delay < 0:
        raise ValueError(f'TR must be at least {min_tr * 1000:.3f} ms.')
    next_line = pp.Block(min_duration=tr_delay, labels=(pp.make_label('LIN', 1, 'INC'),))
    golden_angle = 2 * math.pi * (1 - 2 / (1 + math.sqrt(5)))
    arm_angles = 2 * np.pi / len(spiral.arms) * np.arange(len(spiral.arms))

    def shot(index: int) -> pp.Sequence:
        """Excite with flip angle `index` and read the arm closest to the golden angle `index`."""
        arm = int(np.argmin(np.abs(arm_angles - (index * golden_angle) % (2 * math.pi))))
        scaled = pp.Block(rf=rf.replace(signal=rf.signal * float(flip_angles[index] / math.pi)), gz=gz)
        return pp.Sequence([scaled, excitation[1], spiral.arms[arm].replace(adc=spiral.adc), spoil, next_line])

    soft_delay = pp.make_soft_delay(
        'trig_delay', offset=-min_cardiac_trigger_delay, factor=1.0, default_duration=0.5 - min_cardiac_trigger_delay
    )
    inversion, time_since_inversion = inversion_prep(system)
    preparations = [inversion, pp.Sequence()] + [t2_prep(system, echo_time) for echo_time in t2_prep_echo_times]

    seq = pp.Sequence(system=system)
    seq += noise_scan(spiral.adc, system)
    seq.append(pp.Block(min_duration=label_time, labels=(pp.make_label('LIN', 0),)))
    for heartbeat in range(n_heartbeats):
        prep = preparations[heartbeat % 5]
        seq += cardiac_trigger(min_cardiac_trigger_delay - prep.duration, soft_delay) + prep
        for index in range(heartbeat * n_shots_per_heartbeat, (heartbeat + 1) * n_shots_per_heartbeat):
            seq += shot(index)

    seq.definitions.update(
        Name='cMRF_spiral',
        FOV=[fov, fov, slice_thickness],
        TE=to_float(te),
        TI=to_float(time_since_inversion),
        TR=to_float(min_tr - label_time + tr_delay),  # as played, on the raster
        t2prep_te=[0, 0, *t2_prep_echo_times],
        t1prep_ti=[time_since_inversion, 0, 0, 0, 0],
        slice_thickness=slice_thickness,
        sampling_scheme='spiral',
        number_of_readouts=int(n_readout),
    )
    return seq


if __name__ == '__main__':
    seq = t1_t2_spiral_cmrf(n_readout=64, spiral_undersampling=2)
