"""Shared helpers of the RF designers."""

from __future__ import annotations

import math

import torch

from mr1.seq.events import RF, Scalar
from mr1.seq.make import raise_delay_to_dead_time
from mr1.seq.pulses import _rf
from mr1.seq.system import Opts


def samples_of(duration: float, dwell: float) -> int:
    """Get the number of samples of a pulse, checking that the duration is a multiple of the dwell time."""
    samples = round(duration / dwell)
    if samples < 1 or abs(samples * dwell - duration) > 1e-9 * duration:
        raise ValueError(f'The duration {duration} s must be a positive multiple of the dwell time {dwell} s')
    return samples


def designed_rf(
    rotation: torch.Tensor,
    dwell: float,
    center: Scalar,
    *,
    delay: float | None,
    freq_offset: Scalar,
    phase_offset: Scalar,
    freq_ppm: Scalar,
    phase_ppm: Scalar,
    system: Opts,
    use: str,
) -> RF:
    """Make an RF event from the rotation of each sample [rad], with its profile phase at the center.

    The RF phase at the center is ``phase_offset + 2π freq_offset center`` (and so for ppm), see
    `RF.carrier`; the frequency term is undone, so that the profile at the RF frequency is the
    designed one rotated by the phase offset. The delay defaults to the RF dead time.
    """
    rf = _rf(
        rotation / (2 * math.pi * dwell),
        dwell,
        center,
        delay=system.rf_dead_time if delay is None else delay,
        system=system,
        freq_offset=freq_offset,
        phase_offset=phase_offset,
        freq_ppm=freq_ppm,
        phase_ppm=phase_ppm,
        use=use,
    )
    carrier = (-2 * math.pi * rf.center * rf.freq_offset).to(rf.signal.device)
    rf.signal = rf.signal * torch.polar(torch.ones_like(carrier), carrier)
    rf.phase_ppm = rf.phase_ppm - 2 * math.pi * rf.center * rf.freq_ppm
    raise_delay_to_dead_time(rf)
    return rf


def recenter(rf: RF, center: torch.Tensor) -> None:
    """Move the center of a designed pulse, keeping the profile phase at the RF frequency (see `designed_rf`)."""
    shift = center - rf.center
    carrier = (-2 * math.pi * shift * rf.freq_offset).to(rf.signal.device)
    rf.signal = rf.signal * torch.polar(torch.ones_like(carrier), carrier)
    rf.phase_ppm = rf.phase_ppm - 2 * math.pi * shift * rf.freq_ppm
    rf.center = center
