# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Times on the scanner rasters, delays that fill up to a TE or TR, and cardiac triggering."""

import math
from typing import Literal

import numpy as np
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
    delay = round_to_raster(target - minimum, system.block_duration_raster)
    if delay < 0:
        raise ValueError(f'{name} must be at least {float(minimum) * 1000:.3f} ms.')
    return delay


def readout_flat_time(n_samples: int, dwell: float, system: pp.Opts) -> float:
    """Get a readout duration on the gradient raster: `n_samples` times the ADC-raster dwell time closest to `dwell`."""
    ratio = n_samples * system.adc_raster_time / system.grad_raster_time
    start = int(max(np.floor(dwell / system.adc_raster_time), 1))

    def on_raster(m: int) -> bool:
        return bool(np.isclose(m * ratio, np.round(m * ratio), atol=1e-9))

    smaller = next((m for m in range(start, 1, -1) if on_raster(m)), None)
    larger = next((m for m in range(start, 10000) if on_raster(m)), None)
    candidates = [float(m * system.adc_raster_time) for m in (larger, smaller) if m is not None]
    if not candidates:
        raise ValueError('No ADC dwell time found within the search range.')
    return min(candidates, key=lambda d: abs(dwell - d)) * n_samples  # the larger dwell time on a tie


def cardiac_trigger(duration: Time, soft_delay: pp.SoftDelay) -> pp.Sequence:
    """Wait for the cardiac trigger in a block of `duration` [s], then for the operator-adjustable `soft_delay`."""
    trigger = pp.Sequence()
    trigger.add_block(pp.make_trigger('physio1', duration=duration))
    trigger.add_block(soft_delay)
    return trigger
