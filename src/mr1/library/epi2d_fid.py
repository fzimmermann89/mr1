# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Single-shot gradient-echo (FID) 2D EPI with ramp sampling, partial Fourier, navigators and a noise scan."""

import math
from typing import Literal

import mr1.seq as pp
from mr1.library.parts.epi import epi_navigator, epi_noise_scan, epi_readout
from mr1.library.parts.pulses import slice_selective_pulse
from mr1.library.parts.system import SYSTEM
from mr1.library.parts.timing import Time, fill_delay, wait
from mr1.seq.events import to_float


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
    rf, gz, gzr = slice_selective_pulse(system, math.pi / 2, slice_thickness)
    if navigator:
        sign = -1 if n_navigators % 2 else 1  # the navigators end where the EPI starts
        navigators = epi_navigator(epi, gzr, n_navigators, n_phase_encoding // 2, sign)
        phase_encode = pp.Block(gy=epi.gy_pre, labels=(pp.make_label('NAV', 0),))
    else:
        navigators = pp.Sequence()
        phase_encode = pp.Block.from_events(*pp.align(left=[gzr], right=[epi.gx_pre, epi.gy_pre]))

    def excitation(slice_: int, te_delay: Time = 0.0) -> pp.Sequence:
        """Excite slice `slice_`, then the navigators, the TE delay, and the pre-phasers of the EPI readout."""
        offset = gz.amplitude * slice_thickness * (slice_ - (n_slices - 1) / 2)
        excite = pp.Block(rf=rf.replace(freq_offset=offset), gz=gz, labels=(pp.make_label('SLC', slice_),))
        return pp.Sequence([excite, *navigators, *wait(te_delay), phase_encode])

    shortest = excitation(0)
    min_te = shortest.duration - shortest.rf_times().excitation[0] + epi.time_to_center
    te_delay = fill_delay(te, min_te, system, 'TE')
    min_tr = shortest.duration + epi.train.duration + te_delay
    tr_delay = fill_delay(tr, min_tr, system, 'TR')

    seq = pp.Sequence(system=system)
    if noise:
        seq += epi_noise_scan(epi.adc, system)
    for slice_ in range(n_slices):
        seq += excitation(slice_, te_delay) + epi.train + wait(tr_delay)

    seq.definitions.update(
        epi.definitions,
        FOV=[fov, fov, slice_thickness * n_slices],
        ReconMatrix=(n_readout, n_phase_encoding, n_slices),
        SliceThickness=slice_thickness,
        TE=to_float(min_te + te_delay),
        TR=to_float(min_tr + tr_delay),
        ReadoutOversamplingFactor=oversampling,
    )
    return seq


if __name__ == '__main__':
    seq = epi2d_fid()
