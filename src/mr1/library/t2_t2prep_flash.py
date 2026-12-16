# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Cardiac-triggered FLASH with T2 preparations of several echo times, for T2 mapping."""

import math

import mr1.seq as pp
from mr1.library.parts.preparations import t2_prep
from mr1.library.parts.pulses import rf_spoiling_phases, slice_selective_pulse
from mr1.library.parts.readouts import line_readout, noise_scan
from mr1.library.parts.sampling import cartesian_phase_encoding
from mr1.library.parts.system import SYSTEM
from mr1.library.parts.timing import Time, cardiac_trigger, echo_time, fill_delay, readout_flat_time, wait
from mr1.seq.events import to_float
from mr1.seq.system import round_to_raster


def t2_t2prep_flash(
    system: pp.Opts = SYSTEM,
    te: float | None = None,
    tr: float | None = None,
    t2_prep_echo_times: tuple[float, ...] = (0.0, 0.05, 0.1),
    fov: float = 128e-3,
    n_readout: int = 128,
    acceleration: int = 2,
    n_fully_sampled_center: int = 12,
    n_lines_per_cardiac_cycle: int | None = None,
    slice_thickness: float = 8e-3,
    bandwidth_per_pixel: float = 800,
    n_recovery_cardiac_cycles: int = 3,
) -> pp.Sequence:
    """Create a cardiac-triggered FLASH with T2 preparations, for T2 mapping.

    One image per T2 preparation echo time. The preparation and the readout follow the trigger such
    that the k-space center is at a fixed time after it.

    Parameters
    ----------
    system
        System limits.
    te
        Echo time [s]; None: the shortest.
    tr
        Repetition time [s]; None: the shortest.
    t2_prep_echo_times
        Echo times of the T2 preparation [s]; one image each. 0: no preparation.
    fov
        Field of view in the slice plane [m].
    n_readout
        Matrix size along the readout; the readout is oversampled by 2.
    acceleration
        Undersampling factor of the phase encoding outside the center.
    n_fully_sampled_center
        Number of fully sampled phase encoding lines in the k-space center.
    n_lines_per_cardiac_cycle
        Phase encoding lines acquired after each cardiac trigger; None: all.
    slice_thickness
        Slice thickness [m].
    bandwidth_per_pixel
        Receiver bandwidth per pixel [Hz].
    n_recovery_cardiac_cycles
        Cardiac cycles without RF between the acquisitions, for T1 recovery.

    Returns
    -------
        The sequence, with the ``FOV``, ``TE`` and ``TR`` definitions.
    """
    if not t2_prep_echo_times:
        raise ValueError('Give at least one T2 preparation echo time.')
    oversampling = 2
    # the longest T2 preparation and its spoiler, on the block raster
    min_cardiac_trigger_delay = round_to_raster(max(t2_prep_echo_times) + 0.05, system.block_duration_raster, 'ceil')
    rf, gz, gzr = slice_selective_pulse(system, math.radians(12), slice_thickness)
    n_samples = n_readout * oversampling
    dwell = round_to_raster(1.0 / (bandwidth_per_pixel * n_samples), system.adc_raster_time)
    flat_time = readout_flat_time(n_samples, dwell, system)
    pre_duration = 0.8e-3
    readout = line_readout(
        system, fov=fov, n_readout=n_readout, flat_time=flat_time, oversampling=oversampling, pre_duration=pre_duration
    )
    lines, center = cartesian_phase_encoding(n_readout, acceleration, n_fully_sampled_center, n_lines_per_cardiac_cycle)
    n_lines_per_cardiac_cycle = n_lines_per_cardiac_cycle or len(lines)
    gz_spoil = pp.make_trapezoid('z', area=4 / slice_thickness, duration=0.8e-3, system=system)

    def repetition(
        line: int, contrast: int, phase: float = 0.0, te_delay: Time = 0.0, tr_delay: Time = 0.0
    ) -> pp.Sequence:
        """Excite and read one phase encoding line at `phase` [rad]; with a TE, the slice rewinder plays first."""
        labels = (
            pp.make_label('LIN', int(line - lines.min())),
            pp.make_label('IMA', line in center),
            pp.make_label('ECO', contrast),
        )
        gy_pre = pp.make_trapezoid('y', area=line / fov, duration=pre_duration, system=system)
        excite = pp.Block(rf=rf.replace(phase_offset=phase), gz=gz)
        if te is None:
            excitation, gz_pre = pp.Sequence([excite]), gzr
        else:
            excitation, gz_pre = pp.Sequence([excite, pp.Block(gz=gzr)]) + wait(te_delay), None
        return excitation + readout.line(gy_pre, gz_spoil, labels, gz_pre, phase) + wait(tr_delay)

    min_te, min_tr = echo_time(repetition(0, 0)), repetition(0, 0).duration
    te_delay = fill_delay(te, min_te, system, 'TE')
    tr_delay = fill_delay(tr, min_tr + te_delay, system, 'TR')
    soft_delay = pp.make_soft_delay(
        'trig_delay', offset=-min_cardiac_trigger_delay, factor=1.0, default_duration=0.8 - min_cardiac_trigger_delay
    )

    seq = pp.Sequence(system=system)
    seq += noise_scan(readout.adc, system)
    phases = rf_spoiling_phases(117)
    n_cycles = len(lines) // n_lines_per_cardiac_cycle
    for contrast, t2_prep_echo_time in enumerate(t2_prep_echo_times):
        prep = t2_prep(system, t2_prep_echo_time) if t2_prep_echo_time > 0 else pp.Sequence()
        # the k-space center comes `min_cardiac_trigger_delay` after the trigger
        trigger_delay = min_cardiac_trigger_delay - prep.duration - (min_te + te_delay) / 2
        trigger_delay = round_to_raster(trigger_delay, system.block_duration_raster)
        if trigger_delay < 0:
            raise ValueError('The minimum trigger delay is too short for the T2 preparation and the echo time.')
        for cycle in range(n_cycles):
            seq += cardiac_trigger(trigger_delay, soft_delay)
            seq += prep
            for line in lines[cycle * n_lines_per_cardiac_cycle : (cycle + 1) * n_lines_per_cardiac_cycle]:
                seq += repetition(line, contrast, next(phases), te_delay, tr_delay)
            if contrast < len(t2_prep_echo_times) - 1 or cycle < n_cycles - 1:
                seq += cardiac_trigger(min_cardiac_trigger_delay, soft_delay) * n_recovery_cardiac_cycles

    seq.definitions.update(
        FOV=[fov, fov, slice_thickness],
        ReconMatrix=(n_readout, n_readout, 1),
        SliceThickness=slice_thickness,
        TE=to_float(min_te + te_delay),
        TR=to_float(min_tr + te_delay + tr_delay),
        ReadoutOversamplingFactor=oversampling,
    )
    return seq


if __name__ == '__main__':
    seq = t2_t2prep_flash(n_readout=64)
