# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Cardiac-triggered MOLLI 5(3)3 with bSSFP readouts for T1 mapping.

Two inversions, 5 and 3 single-shot images after them, and 3 cardiac cycles of recovery in between.
"""

import numpy as np

import mr1.seq as pp

from ..components.preparations import inversion_prep
from ..components.pulses import slice_selective_pulse
from ..components.readouts import multi_echo_readout, noise_scan
from ..components.sampling import cartesian_phase_encoding
from ..components.system import SYSTEM
from ..components.timing import cardiac_trigger, fill_delay, round_to_raster


def t1_molli_bssfp(
    system: pp.Opts = SYSTEM,
    te: float | None = None,
    tr: float | None = None,
    inversion_times: tuple[float, float] = (0.1, 0.18),
    fov: float = 128e-3,
    n_readout: int = 128,
    acceleration: int = 2,
    n_fully_sampled_center: int = 12,
    partial_echo: float = 1.0,
    slice_thickness: float = 8e-3,
    bandwidth_per_pixel: float = 1000,
    n_startup_pulses: int = 11,
) -> pp.Sequence:
    """Create a cardiac-triggered MOLLI 5(3)3 with single-shot bSSFP images, for T1 mapping.

    Two inversions: 5 images after the first, one per cardiac cycle, 3 cycles of recovery, and 3 images
    after the second. All images are at the same time after the trigger.

    Parameters
    ----------
    system
        System limits.
    te
        Echo time [s]; None: the shortest.
    tr
        Repetition time [s]; None: the shortest.
    inversion_times
        Inversion times of the first image after each of the two inversions [s].
    fov
        Field of view in the slice plane [m].
    n_readout
        Matrix size along the readout; the readout is oversampled by 2.
    acceleration
        Undersampling factor of the phase encoding outside the center.
    n_fully_sampled_center
        Number of fully sampled phase encoding lines in the k-space center.
    partial_echo
        Fraction of the readout that is acquired, in [0.5, 1]; less than 1 shortens the echo time.
    slice_thickness
        Slice thickness [m].
    bandwidth_per_pixel
        Receiver bandwidth per pixel [Hz].
    n_startup_pulses
        Number of bSSFP pulses with linearly increasing flip angle before each image.

    Returns
    -------
        The sequence, with the ``FOV``, ``TE`` and ``TR`` definitions.
    """
    if not 0.5 <= partial_echo <= 1:
        raise ValueError('The partial echo factor must be in [0.5, 1].')
    oversampling = 2
    min_cardiac_trigger_delay = max(inversion_times) + 0.02  # the longest TI and about the inversion pulse
    inversion, time_since_inversion = inversion_prep(system, rf_duration=12e-3)
    rf, gz, gzr = slice_selective_pulse(system, 35 / 180 * np.pi, slice_thickness, duration=0.5e-3, time_bw_product=1.5)
    pre_duration = 0.72e-3
    readout = multi_echo_readout(
        system,
        fov=fov,
        n_readout=n_readout,
        bandwidth_per_pixel=bandwidth_per_pixel,
        oversampling=oversampling,
        partial_echo=partial_echo,
        pre_duration=pre_duration,
    )
    gx, adc, gx_pre, gx_post = readout.gx, readout.adc, readout.gx_pre, readout.gx_post
    lines, center = cartesian_phase_encoding(n_readout, acceleration, n_fully_sampled_center)
    gy_pre_max = pp.make_trapezoid('y', area=1 / fov * n_readout / 2, duration=pre_duration, system=system)

    # with a TE delay, the slice rewinder comes before the pre-phasers; without, together with them
    rewinder_and_pre = max(gzr.end, gx_pre.end) if te is None else gzr.end + gx_pre.end
    min_te = float(rf.duration / 2 + max(rf.ringdown_time, gz.fall_time) + rewinder_and_pre + readout.time_to_echo)
    te_delay = fill_delay(te, min_te, system, 'TE')
    min_tr = float(max(rf.end, gz.end) + rewinder_and_pre + gx.end + max(gzr.end, gx_post.end))
    tr_delay = fill_delay(tr, min_tr + te_delay, system, 'TR')
    current_te, current_tr = min_te + te_delay, min_tr + te_delay + tr_delay
    soft_delay = pp.make_soft_delay(
        'trig_delay', offset=-min_cardiac_trigger_delay, factor=1.0, default_duration=0.8 - min_cardiac_trigger_delay
    )
    # from the start of the startup pulses to the k-space center
    time_to_center = n_startup_pulses * current_tr + current_te + rf.duration / 2 + max(rf.delay, gz.rise_time)

    seq = pp.Sequence(system=system)
    seq += noise_scan(adc, system)
    phase = 0.0
    contrast = 0
    for part, (n_images, ti) in enumerate(zip((5, 3), inversion_times, strict=True)):
        for image in range(n_images):
            if image == 0:
                # TI: from the center of the inversion to the k-space center of the first image
                ti_delay = ti - time_since_inversion - time_to_center
                trigger_delay = round_to_raster(
                    min_cardiac_trigger_delay - ti_delay - inversion.duration, system.block_duration_raster
                )
                if trigger_delay < 0:
                    raise ValueError('The minimum trigger delay is too short for the inversion times.')
                seq += cardiac_trigger(trigger_delay, soft_delay)
                seq += inversion
                seq.add_block(pp.make_delay(round_to_raster(ti_delay, system.block_duration_raster)))
            else:
                trigger_delay = round_to_raster(
                    min_cardiac_trigger_delay - time_to_center, system.block_duration_raster
                )
                seq += cardiac_trigger(trigger_delay, soft_delay)
            for index in range(-n_startup_pulses, len(lines)):
                line = lines[max(index, 0)]
                startup = index < 0
                ramp = (n_startup_pulses + index + 1) / n_startup_pulses if startup else 1.0
                phase = np.pi - phase  # alternating for bSSFP
                seq.add_block(rf.replace(signal=rf.signal * ramp, phase_offset=phase), gz)
                gy_pre = pp.scale_grad(gy_pre_max, line / (n_readout / 2))
                if te is None:
                    seq.add_block(gx_pre, gy_pre, gzr)
                else:
                    seq.add_block(gzr)
                    seq.add_block(pp.make_delay(te_delay))
                    seq.add_block(gx_pre, gy_pre)
                if startup:
                    seq.add_block(gx)
                else:
                    labels = (
                        pp.make_label('LIN', int(line - lines.min())),
                        pp.make_label('IMA', line in center),
                        pp.make_label('ECO', contrast),
                    )
                    seq.add_block(gx, adc.replace(phase_offset=phase), *labels)
                seq.add_block(gx_post, pp.scale_grad(gy_pre_max, -line / (n_readout / 2)), gzr)  # balanced
                if tr_delay > 0:
                    seq.add_block(pp.make_delay(tr_delay))
            contrast += 1
        if part == 0:
            seq += cardiac_trigger(min_cardiac_trigger_delay, soft_delay).blocks * 3  # recovery

    seq.definitions['FOV'] = [fov, fov, slice_thickness]
    seq.definitions['ReconMatrix'] = (n_readout, n_readout, 1)
    seq.definitions['SliceThickness'] = slice_thickness
    seq.definitions['TE'] = min_te + te_delay
    seq.definitions['TR'] = min_tr + te_delay + tr_delay
    seq.definitions['TI'] = list(inversion_times)
    seq.definitions['ReadoutOversamplingFactor'] = oversampling
    return seq


if __name__ == '__main__':
    sequence = t1_molli_bssfp()
    print(sequence, 'timing issues:', sequence.check_timing())
    sequence.write('t1_molli_bssfp.seq')
