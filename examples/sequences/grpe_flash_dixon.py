# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""3D multi-echo FLASH with golden-angle radial phase encoding (GRPE) for Dixon water-fat separation.

The phase encoding points lie on radial spokes in the ky-kz plane; the spokes rotate by the golden
angle. Navigator readouts with both readout polarities follow at the end.
"""

import numpy as np

import mr1.seq as pp

from ..components.pulses import rf_spoiling_phases, slice_selective_pulse
from ..components.readouts import echo_train, multi_echo_readout, noise_scan
from ..components.sampling import GOLDEN_ANGLE_HALF_CIRCLE
from ..components.system import SYSTEM
from ..components.timing import fill_delay


def grpe_flash_dixon(
    system: pp.Opts = SYSTEM,
    te: float | None = None,
    delta_te: float | None = None,
    tr: float | None = None,
    n_echoes: int = 3,
    flip_angle: float = 12,
    fov: tuple[float, float, float] = (128e-3, 128e-3, 128e-3),
    n_readout: int = 128,
    n_rpe_points: int = 128,
    n_rpe_points_per_shot: int = 8,
    n_rpe_spokes: int = 16,
    partial_echo: float = 0.7,
    partial_fourier: float = 0.7,
    bandwidth_per_pixel: float = 1200,
    n_dummy_spokes: int = 2,
) -> pp.Sequence:
    """Create a 3D multi-echo FLASH with golden-angle radial phase encoding (GRPE), for Dixon imaging.

    The phase encoding points lie on spokes in the ky-kz plane, which rotate by the golden angle. The
    points of a spoke are acquired from the center outwards, in interleaved shots. Readouts of the
    k-space center line with both gradient polarities follow, labelled ``NAV``, for phase correction.

    Parameters
    ----------
    system
        System limits.
    te
        Echo time [s]; None: the shortest.
    delta_te
        Echo spacing [s]; None: the shortest.
    tr
        Repetition time [s]; None: the shortest.
    n_echoes
        Number of echoes.
    flip_angle
        Flip angle of the excitation [°].
    fov
        Field of view in (x, y, z) [m]; the excited slab is as thick as the z FOV.
    n_readout
        Matrix size along the readout; the readout is oversampled by 2.
    n_rpe_points
        Number of phase encoding points along a full spoke (before partial Fourier).
    n_rpe_points_per_shot
        Number of points acquired in one shot of a spoke.
    n_rpe_spokes
        Number of spokes.
    partial_echo
        Fraction of the readout that is acquired, in [0.5, 1]; less than 1 shortens the echo time.
    partial_fourier
        Fraction of each spoke that is acquired, in [0.5, 1].
    bandwidth_per_pixel
        Receiver bandwidth per pixel [Hz].
    n_dummy_spokes
        Number of spokes without ADC at the start, to reach the steady state.

    Returns
    -------
        The sequence, with the ``FOV``, ``TE`` and ``TR`` definitions.
    """
    if not (0.5 <= partial_echo <= 1 and 0.5 <= partial_fourier <= 1):
        raise ValueError('The partial echo and partial Fourier factors must be in [0.5, 1].')
    fov_x, fov_y, fov_z = fov
    oversampling = 2
    rpe_shifts = [0, 0.5, 0.25, 0.75]  # shift of the points along consecutive spokes [Δky]
    rf, gz, gzr = slice_selective_pulse(system, flip_angle / 180 * np.pi, fov_z, duration=0.6e-3, time_bw_product=2)
    readout = multi_echo_readout(
        system,
        fov=fov_x,
        n_readout=n_readout,
        bandwidth_per_pixel=bandwidth_per_pixel,
        oversampling=oversampling,
        partial_echo=partial_echo,
        pre_duration=1e-3,
    )
    gx_pre = readout.gx_pre
    pre_duration = float(gx_pre.end)
    gx_spoil = pp.make_trapezoid('x', area=oversampling * n_readout * 1 / fov_x, duration=1.9e-3, system=system)

    # points along a spoke: centric, then interleaved over the shots
    delta_ky = 1 / fov_y
    n_points = int(((n_rpe_points * partial_fourier) // n_rpe_points_per_shot) * n_rpe_points_per_shot)
    n_shots = n_points // n_rpe_points_per_shot
    phase_areas = (np.arange(n_points) - n_rpe_points / 2) * delta_ky
    centric = np.argsort(np.abs(phase_areas), kind='stable')
    points = np.concatenate([centric[shot::n_shots] for shot in range(n_shots)])

    # the slice rewinder plays with the pre-phasers
    min_te = float(
        rf.duration / 2 + max(rf.ringdown_time, gz.fall_time) + max(gzr.end, gx_pre.end) + readout.time_to_echo
    )
    te_delay = fill_delay(te, min_te, system, 'TE')
    train, echo_times = echo_train(readout, n_echoes, system, delta_te=delta_te)
    min_tr = float(
        max(rf.end, gz.end) + max(gzr.end, gx_pre.end) + train.duration + max(gx_spoil.end, readout.gx_post.end)
    )
    tr_delay = fill_delay(tr, min_tr + te_delay, system, 'TR')

    seq = pp.Sequence(system=system)
    seq += noise_scan(readout.adc, system, partition_label='PAR')
    phases = rf_spoiling_phases(117)
    for spoke in range(-n_dummy_spokes, n_rpe_spokes):
        for point in points:
            phase = next(phases)
            seq.add_block(rf.replace(phase_offset=phase), gz)
            shift = rpe_shifts[spoke % len(rpe_shifts)] if np.abs(phase_areas[point]) > 1e-5 else 0.0
            # the phase encoding along the spoke: a ky gradient, rotated around x into the ky-kz plane
            along_spoke = pp.make_trapezoid(
                'y', area=phase_areas[point] + shift * delta_ky, duration=pre_duration, system=system
            )
            rotated = {
                g.channel: g
                for g in pp.rotate(along_spoke, angle=GOLDEN_ANGLE_HALF_CIRCLE * spoke, axis='x')
                if isinstance(g, pp.TrapezoidGradient)
            }
            gy_pre = rotated['y']
            gz_pre = rotated.get('z', pp.make_trapezoid('z', area=0, duration=pre_duration, system=system))
            gz_pre_and_rewinder = pp.make_trapezoid(
                'z', area=gz_pre.area + gzr.area, duration=pre_duration, system=system
            )
            labels = pp.make_label('LIN', int(point)), pp.make_label('PAR', spoke)
            seq.add_block(gx_pre, gy_pre, gz_pre_and_rewinder, *labels)
            if te_delay > 0:
                seq.add_block(pp.make_delay(te_delay))
            if spoke >= 0:
                seq += echo_train(readout, n_echoes, system, delta_te=delta_te, phase=phase)[0]
            else:
                seq.add_block(pp.make_delay(train.duration))
            seq.add_block(gx_spoil, pp.scale_grad(gy_pre, -1), pp.scale_grad(gz_pre, -1))
            if tr_delay > 0:
                seq.add_block(pp.make_delay(tr_delay))

    # navigators: the k-space center line, with both readout polarities, 4 averages
    seq.add_block(pp.make_label('NAV', True))
    for average in range(4):
        for repetition, sign in enumerate((1, -1)):
            phase = next(phases)
            seq.add_block(rf.replace(phase_offset=phase), gz)
            seq.add_block(pp.scale_grad(gx_pre, sign), pp.make_label('AVG', average), pp.make_label('REP', repetition))
            if te_delay > 0:
                seq.add_block(pp.make_delay(te_delay))
            seq += echo_train(readout, n_echoes, system, delta_te=delta_te, sign=sign, phase=phase)[0]
            seq.add_block(gx_spoil)
            if tr_delay > 0:
                seq.add_block(pp.make_delay(tr_delay))
    seq.add_block(pp.make_label('NAV', False))

    seq.definitions['FOV'] = [fov_x, fov_y, fov_z]
    seq.definitions['ReconMatrix'] = (n_readout, n_rpe_points, n_rpe_points)
    seq.definitions['SliceThickness'] = fov_z
    seq.definitions['TE'] = [min_te + te_delay + echo - echo_times[0] for echo in echo_times]
    seq.definitions['TR'] = min_tr + te_delay + tr_delay
    seq.definitions['ReadoutOversamplingFactor'] = oversampling
    return seq


if __name__ == '__main__':
    sequence = grpe_flash_dixon()
    print(sequence, 'timing issues:', sequence.check_timing())
    sequence.write('grpe_flash_dixon.seq')
