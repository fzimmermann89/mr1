# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Single-shot gradient-echo (FID) 2D EPI with ramp sampling, partial Fourier, navigators and a noise scan."""

from typing import Literal

import numpy as np

import mr1.seq as pp

from ..components.epi import epi_navigator, epi_noise_scan, epi_readout
from ..components.pulses import slice_selective_pulse
from ..components.system import SYSTEM
from ..components.timing import fill_delay


def epi2d_fid(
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
    """Create a single-shot gradient-echo (FID) EPI.

    The slices are excited one after another; each is read in one echo train.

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
    # from the end of the excitation to the start of the EPI readouts
    if navigator:
        to_readout = max(gzr.end, epi.gx_pre.end) + n_navigators * epi.gx.end + epi.gy_pre.end
    else:
        to_readout = max(gzr.end, epi.gx_pre.end)
    min_te = float(rf.duration / 2 + max(rf.ringdown_time, gz.fall_time) + to_readout + epi.time_to_center)
    te_delay = fill_delay(te, min_te, system, 'TE')
    min_tr = float(max(rf.end, gz.end) + to_readout + epi.train.duration + te_delay)
    tr_delay = fill_delay(tr, min_tr, system, 'TR')

    seq = pp.Sequence(system=system)
    if noise:
        seq += epi_noise_scan(epi.adc, system)
    for slice_ in range(n_slices):
        rf.freq_offset = gz.amplitude * slice_thickness * (slice_ - (n_slices - 1) / 2)
        seq.add_block(rf, gz, pp.make_label('SLC', slice_))
        if navigator:
            sign = -1 if n_navigators % 2 else 1  # the navigators end where the EPI starts
            seq += epi_navigator(epi, gzr, n_navigators, n_phase_encoding // 2, sign, system)
            seq.add_block(pp.make_delay(te_delay))
            seq.add_block(epi.gy_pre, pp.make_label('NAV', 0))
        else:
            seq.add_block(pp.make_delay(te_delay))
            seq.add_block(*pp.align(left=[gzr], right=[epi.gx_pre, epi.gy_pre]))
        seq += epi.train
        if tr_delay > 0:
            seq.add_block(pp.make_delay(tr_delay))

    seq.definitions.update(epi.definitions)
    seq.definitions['FOV'] = [fov, fov, slice_thickness * n_slices]
    seq.definitions['ReconMatrix'] = (n_readout, n_phase_encoding, n_slices)
    seq.definitions['SliceThickness'] = slice_thickness
    seq.definitions['TE'] = min_te + te_delay
    seq.definitions['TR'] = min_tr + tr_delay
    seq.definitions['ReadoutOversamplingFactor'] = oversampling
    return seq


if __name__ == '__main__':
    sequence = epi2d_fid()
    print(sequence, 'timing issues:', sequence.check_timing())
    sequence.write('epi2d_fid.seq')
