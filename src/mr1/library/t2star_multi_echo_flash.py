# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Cardiac-triggered multi-echo FLASH for T2* mapping, with partial echo and undersampled Cartesian encoding."""

import math

import mr1.seq as pp
from mr1.library.parts.pulses import rf_spoiling_phases, slice_selective_pulse
from mr1.library.parts.readouts import echo_train, multi_echo_readout, noise_scan
from mr1.library.parts.sampling import cartesian_phase_encoding
from mr1.library.parts.system import SYSTEM
from mr1.library.parts.timing import Time, cardiac_trigger, echo_time, fill_delay, wait
from mr1.seq.events import to_float
from mr1.seq.system import round_to_raster


def t2star_multi_echo_flash(
    system: pp.Opts = SYSTEM,
    te: float | None = None,
    delta_te: float | None = None,
    tr: float | None = None,
    n_echoes: int = 3,
    fov: float = 128e-3,
    n_readout: int = 128,
    partial_echo: float = 0.7,
    acceleration: int = 2,
    n_fully_sampled_center: int = 12,
    n_lines_per_cardiac_cycle: int = 16,
    slice_thickness: float = 8e-3,
    bandwidth_per_pixel: float = 800,
    min_cardiac_trigger_delay: float = 0.1,
) -> pp.Sequence:
    """Create a cardiac-triggered multi-echo FLASH for T2* mapping.

    Bipolar readouts with a partial echo, and undersampled Cartesian phase encoding in low-high order.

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
    fov
        Field of view in the slice plane [m].
    n_readout
        Matrix size along the readout; the readout is oversampled by 2.
    partial_echo
        Fraction of the readout that is acquired, in [0.5, 1]; less than 1 shortens the echo time.
    acceleration
        Undersampling factor of the phase encoding outside the center.
    n_fully_sampled_center
        Number of fully sampled phase encoding lines in the k-space center.
    n_lines_per_cardiac_cycle
        Phase encoding lines acquired after each cardiac trigger.
    slice_thickness
        Slice thickness [m].
    bandwidth_per_pixel
        Receiver bandwidth per pixel [Hz].
    min_cardiac_trigger_delay
        Shortest delay between the trigger and the k-space center [s], rounded up to the block raster; must
        exceed half the echo time.

    Returns
    -------
        The sequence, with the ``FOV``, ``TE`` and ``TR`` definitions.
    """
    if not 0.5 <= partial_echo <= 1:
        raise ValueError('The partial echo factor must be in [0.5, 1].')
    oversampling = 2
    rf, gz, gzr = slice_selective_pulse(system, math.radians(12), slice_thickness)
    pre_duration = 0.8e-3
    readout = multi_echo_readout(
        system,
        fov=fov,
        n_readout=n_readout,
        bandwidth_per_pixel=bandwidth_per_pixel,
        oversampling=oversampling,
        partial_echo=partial_echo,
        pre_duration=pre_duration,
    )
    lines, center = cartesian_phase_encoding(n_readout, acceleration, n_fully_sampled_center, n_lines_per_cardiac_cycle)
    gz_spoil = pp.make_trapezoid('z', area=4 / slice_thickness, duration=0.8e-3, system=system)

    echo_times = echo_train(readout, n_echoes, system, delta_te=delta_te)[1]

    def repetition(line: int, phase: float = 0.0, te_delay: Time = 0.0, tr_delay: Time = 0.0) -> pp.Sequence:
        """Excite at `phase` [rad] and read the echoes of one line; with a TE, the slice rewinder plays first."""
        labels = pp.make_label('LIN', int(line - lines.min())), pp.make_label('IMA', line in center)
        gy_pre = pp.make_trapezoid('y', area=1 / fov * line, duration=pre_duration, system=system)
        excite = pp.Block(rf=rf.replace(phase_offset=phase), gz=gz)
        if te is None:
            excitation, gz_pre = pp.Sequence([excite]), gzr
        else:
            excitation, gz_pre = pp.Sequence([excite, pp.Block(gz=gzr)]) + wait(te_delay), None
        prephase = pp.Block(gx=readout.gx_pre, gy=gy_pre, gz=gz_pre, labels=labels)
        train = echo_train(readout, n_echoes, system, delta_te=delta_te, phase=phase)[0]
        rephase = pp.Block(gx=readout.gx_post, gy=pp.scale_grad(gy_pre, -1), gz=gz_spoil)
        return pp.Sequence([*excitation, prephase, *train, rephase, *wait(tr_delay)])

    min_te, min_tr = echo_time(repetition(0), readout.n_pre_echo), repetition(0).duration
    te_delay = fill_delay(te, min_te, system, 'TE')
    tr_delay = fill_delay(tr, min_tr + te_delay, system, 'TR')
    min_cardiac_trigger_delay = round_to_raster(min_cardiac_trigger_delay, system.block_duration_raster, 'ceil')
    soft_delay = pp.make_soft_delay(
        'trig_delay', offset=-min_cardiac_trigger_delay, factor=1.0, default_duration=0.4 - min_cardiac_trigger_delay
    )
    trigger_delay = round_to_raster(min_cardiac_trigger_delay - (min_te + te_delay) / 2, system.block_duration_raster)
    if trigger_delay < 0:
        raise ValueError('The minimum trigger delay is too short for this echo time.')

    seq = pp.Sequence(system=system)
    seq += noise_scan(readout.adc, system)
    phases = rf_spoiling_phases(117)
    for cycle in range(len(lines) // n_lines_per_cardiac_cycle):
        seq += cardiac_trigger(trigger_delay, soft_delay)
        for line in lines[cycle * n_lines_per_cardiac_cycle : (cycle + 1) * n_lines_per_cardiac_cycle]:
            seq += repetition(line, next(phases), te_delay, tr_delay)

    seq.definitions.update(
        FOV=[fov, fov, slice_thickness],
        ReconMatrix=(n_readout, n_readout, 1),
        SliceThickness=slice_thickness,
        TE=[to_float(min_te + te_delay + echo - echo_times[0]) for echo in echo_times],
        TR=to_float(min_tr + te_delay + tr_delay),
        ReadoutOversamplingFactor=oversampling,
    )
    return seq


if __name__ == '__main__':
    seq = t2star_multi_echo_flash(n_readout=64)
