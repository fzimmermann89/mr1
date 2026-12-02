"""Snapping a sequence onto raster times, e.g. after optimizing its times continuously, see `Sequence.snap`."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

import torch

from mr1.seq.events import (
    ADC,
    EPS,
    RF,
    ArbitraryGradient,
    SoftDelay,
    TrapezoidGradient,
    Trigger,
    as_float64,
    to_float,
)
from mr1.seq.system import Opts, Rasters, RoundingMethod, round_to_raster

if TYPE_CHECKING:
    from mr1.seq.sequence import Block, Sequence

T = TypeVar('T')


def _on(value: torch.Tensor, raster: float) -> bool:
    """Check that all times of `value` lie on `raster`."""
    steps = value.detach().to(torch.float64) / raster
    return bool(((steps - steps.round()).abs() < 1e-6).all())


def _snap(value: torch.Tensor, raster: float, method: RoundingMethod = 'round') -> torch.Tensor:
    """Round times to a raster, keeping times already on it as they are."""
    return value if _on(value, raster) else round_to_raster(value, raster, method)


def _trapezoid(grad: TrapezoidGradient, rasters: Rasters) -> TrapezoidGradient:
    times = (grad.rise_time, grad.flat_time, grad.fall_time, grad.delay)
    if all(_on(t, rasters.grad) for t in times):
        return grad
    rise, fall = _snap(grad.rise_time, rasters.grad, 'ceil'), _snap(grad.fall_time, rasters.grad, 'ceil')
    flat, delay = _snap(grad.flat_time, rasters.grad), _snap(grad.delay, rasters.grad)
    effective = flat + (rise + fall) / 2
    amplitude = grad.area / effective if to_float(effective) > 0 else grad.amplitude  # keep the area
    return grad.replace(amplitude=amplitude, rise_time=rise, flat_time=flat, fall_time=fall, delay=delay)


def _arbitrary(grad: ArbitraryGradient, rasters: Rasters) -> ArbitraryGradient:
    raster = rasters.grad
    delay = _snap(grad.delay, raster)
    if grad.time is not None:
        time = _snap(grad.time, raster)
        return grad if time is grad.time and delay is grad.delay else grad.replace(time=time, delay=delay)
    if math.isclose(to_float(grad.dwell) * (2 if grad.oversampled else 1), raster):
        return grad if delay is grad.delay else grad.replace(delay=delay)
    waveform = grad.resample(raster)  # at the centers of the raster steps
    return grad.replace(waveform=waveform, oversampled=False, dwell=as_float64(raster), delay=delay)


def _rf(rf: RF, rasters: Rasters) -> RF:
    raster = rasters.rf
    delay = _snap(rf.delay, raster)
    if to_float(delay) < to_float(rf.dead_time) - EPS:
        delay = torch.maximum(delay, rf.dead_time.to(delay.device))
    if rf.time is not None:
        time = _snap(rf.time, raster)
        return rf if time is rf.time and delay is rf.delay else rf.replace(time=time, delay=delay)
    if math.isclose(to_float(rf.dwell), raster):
        return rf if delay is rf.delay else rf.replace(delay=delay)
    # Resample the held samples onto the raster, keeping the duration (rounded) and the integral.
    duration = round_to_raster(rf.duration, raster)
    n = max(1, round(to_float(duration) / raster))
    follows = duration / n
    dwell = as_float64(raster).to(follows.device) + (follows - follows.detach())
    centers = (torch.arange(n, dtype=torch.float64, device=rf.signal.device) + 0.5) * dwell.detach()
    index = torch.clamp((centers / rf.dwell.detach()).floor().long(), 0, len(rf.signal) - 1)
    signal = rf.signal[index]
    total = (signal * dwell).sum()
    if to_float(total.abs()) > 0:
        signal = signal * (rf.integral() / total)
    return rf.replace(signal=signal, dwell=dwell, delay=delay)


def _adc(adc: ADC, rasters: Rasters) -> ADC:
    delay = _snap(adc.delay, rasters.rf)  # ADC delays are on the RF raster, as in Pulseq
    if to_float(delay) < to_float(adc.dead_time) - EPS:
        delay = torch.maximum(delay, adc.dead_time.to(delay.device))
    dwell = adc.dwell if _on(adc.dwell, rasters.adc) else torch.clamp_min(_snap(adc.dwell, rasters.adc), rasters.adc)
    return adc if delay is adc.delay and dwell is adc.dwell else adc.replace(delay=delay, dwell=dwell)


def _trigger(trigger: Trigger, rasters: Rasters) -> Trigger:
    delay, duration = _snap(trigger.delay, rasters.grad), _snap(trigger.duration, rasters.grad)
    if delay is trigger.delay and duration is trigger.duration:
        return trigger
    return trigger.replace(delay=delay, duration=torch.clamp_min(duration, rasters.grad))


def _soft_delay(soft: SoftDelay, rasters: Rasters) -> SoftDelay:
    offset = _snap(soft.offset, 1e-6)  # whole microseconds, as Pulseq stores them
    default = _snap(soft.default_duration, rasters.block)
    if offset is soft.offset and default is soft.default_duration:
        return soft
    return soft.replace(offset=offset, default_duration=default)


def _block(block: Block, rasters: Rasters, once: Callable[[Any, Callable[[Any], Any]], Any]) -> Block:
    changes: dict[str, Any] = {}
    snappers: dict[str, Callable[[Any], Any]] = {
        'rf': lambda e: _rf(e, rasters),
        'adc': lambda e: _adc(e, rasters),
        'soft_delay': lambda e: _soft_delay(e, rasters),
    }
    for slot in ('rf', 'gx', 'gy', 'gz', 'adc', 'soft_delay'):
        event = getattr(block, slot)
        if event is None:
            continue
        if slot in snappers:
            snapped = once(event, snappers[slot])
        elif isinstance(event, TrapezoidGradient):
            snapped = once(event, lambda e: _trapezoid(e, rasters))
        else:
            snapped = once(event, lambda e: _arbitrary(e, rasters))
        if snapped is not event:
            changes[slot] = snapped
    triggers = tuple(once(t, lambda e: _trigger(e, rasters)) for t in block.triggers)
    if any(new is not old for new, old in zip(triggers, block.triggers, strict=True)):
        changes['triggers'] = triggers
    snapped_block = block.replace(**changes) if changes else block
    if block.soft_delay is None:
        minimum = None if block.min_duration is None else as_float64(block.min_duration)
        if minimum is not None and not _on(minimum, rasters.block):
            minimum = round_to_raster(minimum, rasters.block, 'ceil')
        duration = snapped_block.duration if minimum is None else torch.maximum(snapped_block.end, minimum)
        if not _on(duration, rasters.block):  # the events end off the raster: round the block up
            minimum = round_to_raster(duration, rasters.block, 'ceil')
        if minimum is not None and minimum is not block.min_duration:
            snapped_block = snapped_block.replace(min_duration=minimum)
    return snapped_block


def snap(seq: Sequence, system: Opts) -> Sequence:
    """Get a copy of `seq` with its times on the rasters of `system`, see `Sequence.snap`."""
    from mr1.seq.sequence import Sequence

    rasters = system.rasters
    if rasters is None:
        raise ValueError('Snapping needs a system with raster times, not continuous ones (None)')
    memo: dict[int, Any] = {}
    keep: list[Any] = []  # the originals stay alive, so their ids are not reused

    def once(item: T, make: Callable[[T], T]) -> T:
        if id(item) not in memo:
            memo[id(item)] = make(item)
            keep.append(item)
        return memo[id(item)]

    blocks = [once(block, lambda b: _block(b, rasters, once)) for block in seq.blocks]
    return Sequence(blocks, definitions=seq.definitions, system=system, larmor_frequency=seq.larmor_frequency)
