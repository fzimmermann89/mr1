# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Single-shot spin-echo 2D EPI with ramp sampling, partial Fourier, navigators and a noise scan."""

from typing import Literal

import numpy as np
import torch

import mr1.seq as pp

from ..components.epi import epi_navigator, epi_noise_scan, epi_readout
from ..components.pulses import slice_selective_pulse
from ..components.system import SYSTEM
from ..components.timing import fill_delay, round_to_raster


def epi2d_se(
    system: pp.Opts = SYSTEM,
    te: float | None = None,
    tr: float | None = None,
    fov: float = 200e-3,
    n_readout: int = 64,
    n_phase_encoding: int = 64,
    n_slices: int = 1,
    slice_thickness: float = 8e-3,
    bandwidth: float = 100e3,
    readout_type: Literal['symmetric', 'flyback'] = 'symmetric',
    oversampling: Literal[1, 2, 4] = 2,
    ramp_sampling: bool = True,
    partial_fourier: float = 0.7,
    navigator: bool = True,
    noise: bool = True,
) -> pp.Sequence:
    """Create a single-shot spin-echo EPI.

    The slices are excited one after another; each is refocused and read in one echo train. With
    navigators, these are acquired between excitation and refocusing.

    Parameters
    ----------
    system
        System limits.
    te
        Echo time, to the k-space center [s]; None: the shortest.
    tr
        Repetition time [s]; None: the shortest.
    fov
        Field of view in the slice plane [m].
    n_readout
        Matrix size along the readout.
    n_phase_encoding
        Number of phase encoding lines.
    n_slices
        Number of slices, acquired one after another.
    slice_thickness
        Slice thickness [m].
    bandwidth
        Receiver bandwidth of one readout line [Hz].
    readout_type
        ``'symmetric'``: bipolar readouts with blips; ``'flyback'``: all readouts in the same direction.
    oversampling
        Readout oversampling factor.
    ramp_sampling
        Sample also on the ramps of the readout gradient; the definitions then describe the regridding.
    partial_fourier
        Fraction of the phase encoding lines that is acquired, in (0.5, 1].
    navigator
        Acquire three readouts without phase encoding before the image, for phase correction.
    noise
        Start with an ADC without RF, for a noise measurement.

    Returns
    -------
        The sequence, with the ``FOV``, ``TE`` and ``TR`` definitions.
    """
    n_navigators = 3 if navigator else 0
    epi = epi_readout(
        system,
        fov=fov,
        n_readout=n_readout,
        n_phase_encoding=n_phase_encoding,
        bandwidth=bandwidth,
        oversampling=oversampling,
        ramp_sampling=ramp_sampling,
        readout_type=readout_type,
        partial_fourier=partial_fourier,
    )
    rf, gz, gzr = slice_selective_pulse(system, np.deg2rad(90.0), slice_thickness)
    rf180, gz_slice, _ = slice_selective_pulse(
        system, np.pi, slice_thickness, duration=1.28e-3 * 2, phase_offset=np.pi / 2, use='refocusing'
    )
    # crushers merged into the ramps of the refocusing slice gradient
    crusher_area, slice_amplitude = float(1.5 * gz.area), float(gz_slice.amplitude)
    ramp_up = pp.make_extended_trapezoid_area('z', area=crusher_area, first=0, last=slice_amplitude, system=system)
    ramp_down = pp.make_extended_trapezoid_area('z', area=crusher_area, first=slice_amplitude, last=0, system=system)
    up_end, down_end = ramp_up.sample_times[-1], ramp_down.sample_times[-1]
    gz180 = pp.make_extended_trapezoid(
        'z',
        times=torch.cat([ramp_up.sample_times, ramp_down.sample_times + up_end + gz_slice.flat_time]),
        amplitudes=torch.cat([ramp_up.waveform, ramp_down.waveform]),
        system=system,
    )
    rf180 = rf180.replace(delay=up_end)

    # from the center of the excitation to the center of the refocusing, and from there to the k-space center
    if navigator:
        to_refocusing_block = max(gzr.end, epi.gx_pre.end) + n_navigators * epi.gx.end + epi.gy_pre.end
    else:
        to_refocusing_block = max(gzr.end, epi.gx_pre.end, epi.gy_pre.end)
    excitation_to_refocusing = (
        rf.duration / 2 + max(rf.ringdown_time, gz.fall_time) + to_refocusing_block + up_end + rf180.duration / 2
    )
    refocusing_to_center = rf180.duration / 2 + down_end + epi.time_to_center
    min_te = 2 * round_to_raster(max(excitation_to_refocusing, refocusing_to_center), system.block_duration_raster)
    te_delay1 = round_to_raster(min_te / 2 - excitation_to_refocusing, system.block_duration_raster)
    te_delay2 = round_to_raster(min_te / 2 - refocusing_to_center, system.block_duration_raster)
    if te is not None:
        if te < min_te:
            raise ValueError(f'TE must be at least {min_te * 1000:.3f} ms.')
        extra = round_to_raster((te - min_te) / 2, system.block_duration_raster)
        te_delay1 += extra
        te_delay2 += extra
    min_tr = float(
        max(rf.end, gz.end)
        + to_refocusing_block
        + te_delay1
        + max(rf180.end, gz180.end)
        + te_delay2
        + epi.train.duration
    )
    tr_delay = fill_delay(tr, min_tr, system, 'TR')

    seq = pp.Sequence(system=system)
    if noise:
        seq += epi_noise_scan(epi.adc, system)
    for slice_ in range(n_slices):
        rf.freq_offset = gz.amplitude * slice_thickness * (slice_ - (n_slices - 1) / 2)
        seq.add_block(rf, gz, pp.make_label('SLC', slice_))
        # the pre-phasers are inverted: the refocusing pulse inverts them again
        if navigator:
            sign = 1 if n_navigators % 2 else -1
            seq += epi_navigator(epi, gzr, n_navigators, n_phase_encoding // 2, sign, system)
            seq.add_block(pp.scale_grad(epi.gy_pre, -1), pp.make_label('NAV', 0))
        else:
            seq.add_block(gzr, pp.scale_grad(epi.gx_pre, -1), pp.scale_grad(epi.gy_pre, -1))
        if te_delay1 > 0:
            seq.add_block(pp.make_delay(te_delay1))
        seq.add_block(rf180, gz180)
        if te_delay2 > 0:
            seq.add_block(pp.make_delay(te_delay2))
        seq += epi.train
        if tr_delay > 0:
            seq.add_block(pp.make_delay(tr_delay))

    seq.definitions.update(epi.definitions)
    seq.definitions['FOV'] = [fov, fov, slice_thickness * n_slices]
    seq.definitions['ReconMatrix'] = (n_readout, n_phase_encoding, n_slices)
    seq.definitions['SliceThickness'] = slice_thickness
    seq.definitions['TE'] = float((excitation_to_refocusing + te_delay1) + (refocusing_to_center + te_delay2))
    seq.definitions['TR'] = min_tr + tr_delay
    seq.definitions['ReadoutOversamplingFactor'] = oversampling
    return seq


if __name__ == '__main__':
    sequence = epi2d_se()
    print(sequence, 'timing issues:', sequence.check_timing())
    sequence.write('epi2d_se.seq')
