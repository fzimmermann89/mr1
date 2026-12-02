# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Times on the scanner rasters, delays that fill up to a TE or TR, and cardiac triggering."""

import math
from typing import Literal

import torch

import mr1.seq as pp

Time = float | torch.Tensor
"""A time [s]: a number, or a 0-d tensor such as ``event.end`` or ``seq.duration``."""


def round_to_raster(value: Time, raster: float, method: Literal['floor', 'round', 'ceil'] = 'round') -> float:
    """Round a time to a raster."""
    steps = float(value) / raster
    if method == 'floor':
        return raster * math.floor(steps)
    if method == 'ceil':
        return raster * math.ceil(steps)
    return raster * round(steps)


def fill_delay(target: float | None, minimum: Time, system: pp.Opts, name: str) -> float:
    """Get the delay on the block raster that extends `minimum` to `target` [s]; 0 without a target."""
    if target is None:
        return 0.0
    delay = round_to_raster(target - float(minimum), system.block_duration_raster)
    if delay < 0:
        raise ValueError(f'{name} must be at least {float(minimum) * 1000:.3f} ms.')
    return delay


def wait(duration: Time) -> pp.Sequence:
    """Get a delay block of `duration` [s]; no block for 0."""
    return pp.Sequence([pp.Block(delay=pp.make_delay(duration))] if duration > 0 else [])


def echo_time(part: pp.Sequence, sample: int | None = None) -> float:
    """Get the time from the center of the first excitation to an ADC sample of `part` [s].

    `sample` counts the samples of all ADCs in `part`; None: the center sample ``n / 2`` of the first ADC.
    """
    if sample is None:
        sample = next(block.adc.num_samples // 2 for block in part if block.adc is not None)
    return float(part.adc_times().samples[sample] - part.rf_times().excitation[0])


def readout_flat_time(n_samples: int, dwell: float, system: pp.Opts) -> float:
    """Get a readout duration on the gradient raster: `n_samples` times the ADC-raster dwell time closest to `dwell`."""
    ratio = n_samples * system.adc_raster_time / system.grad_raster_time
    start = max(math.floor(dwell / system.adc_raster_time), 1)

    def on_raster(m: int) -> bool:
        return math.isclose(m * ratio, round(m * ratio), rel_tol=0, abs_tol=1e-9)

    smaller = next((m for m in range(start, 1, -1) if on_raster(m)), None)
    larger = next((m for m in range(start, 10000) if on_raster(m)), None)
    candidates = [m * system.adc_raster_time for m in (larger, smaller) if m is not None]
    if not candidates:
        raise ValueError('No ADC dwell time found within the search range.')
    return min(candidates, key=lambda d: abs(dwell - d)) * n_samples  # the larger dwell time on a tie


def cardiac_trigger(duration: Time, soft_delay: pp.SoftDelay) -> pp.Sequence:
    """Wait for the cardiac trigger in a block of `duration` [s], then for the operator-adjustable `soft_delay`."""
    return pp.Sequence(
        [
            pp.Block(triggers=(pp.make_trigger('physio1', duration=duration),)),
            pp.Block(soft_delay=soft_delay),
        ]
    )
