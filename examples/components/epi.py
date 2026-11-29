# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Single-shot EPI: the readout train with its pre-phasers, navigators and a noise scan."""

from typing import Literal, NamedTuple

import numpy as np

import mr1.seq as pp

from .timing import round_to_raster


class EpiReadout(NamedTuple):
    """A single-shot EPI readout and its parts."""

    gx: pp.TrapezoidGradient
    adc: pp.ADC
    gx_pre: pp.TrapezoidGradient
    gy_pre: pp.TrapezoidGradient
    train: pp.Sequence
    """The readouts after the pre-phasers, labelled ``LIN``, ``REV`` and ``SEG``, and a spoiler."""
    time_to_center: float
    """Time from the start of `train` to the k-space center [s]."""
    definitions: dict[str, object]
    """With ramp sampling: the Pulseq definitions for regridding the samples."""


def epi_readout(
    system: pp.Opts,
    *,
    fov: float,
    n_readout: int,
    n_phase_encoding: int,
    bandwidth: float,
    oversampling: int = 2,
    ramp_sampling: bool = True,
    readout_type: Literal['symmetric', 'flyback'] = 'symmetric',
    partial_fourier: float = 1.0,
) -> EpiReadout:
    """Get an EPI readout with partial Fourier, either bipolar ('symmetric') or with flyback gradients."""
    if not 0.5 < partial_fourier <= 1.0:
        raise ValueError('The partial Fourier factor must be in (0.5, 1].')
    readout_time = n_readout / bandwidth
    delta_kx = 1 / (fov * oversampling)
    delta_ky = 1 / fov
    blip_duration = np.ceil(2 * np.sqrt(delta_ky / system.max_slew) / 10e-6 / 2) * 10e-6 * 2
    gy_blip = pp.make_trapezoid('y', area=delta_ky, duration=blip_duration, system=system)
    encoding_area = n_readout * delta_kx * oversampling
    if ramp_sampling:
        # The ADC also samples on the ramps; outside the blips, the readout encodes `encoding_area`.
        half_blip = blip_duration / 2
        gx = pp.make_trapezoid(
            'x',
            area=encoding_area + half_blip**2 * system.max_slew,
            duration=half_blip + readout_time + half_blip,
            system=system,
        )
        if gx.fall_time != gx.rise_time:
            raise ValueError('Ramp sampling needs equal rise and fall times.')
        slew = gx.amplitude / gx.rise_time
        gx.amplitude = gx.amplitude * encoding_area / (gx.area - slew * half_blip**2)
    else:
        gx = pp.make_trapezoid('x', flat_area=encoding_area, flat_time=readout_time, system=system)
    dwell = round_to_raster(delta_kx / gx.amplitude, system.adc_raster_time)
    n_samples = round(readout_time / dwell / 4) * 4
    adc_delay = gx.rise_time + gx.flat_time / 2 - dwell * (n_samples / 2 + 0.5) + dwell / 2
    adc = pp.make_adc(n_samples, dwell=dwell, delay=round_to_raster(adc_delay, system.rf_raster_time), system=system)

    n_after_center = int(np.ceil(n_phase_encoding / 2 + 1))
    n_before_center = max(1, int(np.ceil(partial_fourier * n_phase_encoding)) - n_after_center)
    n_lines = n_before_center + n_after_center
    gx_pre = pp.make_trapezoid('x', area=-gx.area / 2, system=system)
    gy_pre = pp.make_trapezoid('y', area=-n_before_center * delta_ky, system=system)
    gx_pre, gy_pre = pp.align(right=[gx_pre, gy_pre])

    train = pp.Sequence(system=system)
    labels = [pp.make_label('LIN', 0)] + [pp.make_label('LIN', 1, 'INC')] * (n_lines - 1)
    if readout_type == 'symmetric':
        first_half, second_half = pp.split_gradient_at(gy_blip, blip_duration / 2, system=system)
        blip_up, blip_down, _ = pp.align(right=first_half, left=[second_half, gx])
        blips = [blip_up] + [pp.add_gradients([blip_down, blip_up], system=system)] * (n_lines - 2) + [blip_down]
        for line, (blip, label) in enumerate(zip(blips, labels, strict=True)):
            reverse = line % 2 == 1
            train.add_block(
                pp.scale_grad(gx, -1 if reverse else 1),
                blip,
                adc,
                label,
                pp.make_label('REV', reverse),
                pp.make_label('SEG', reverse),
            )
        time_to_center = n_before_center * gx.end
    elif readout_type == 'flyback':
        gx_flyback = pp.make_trapezoid('x', area=-gx.area, system=system)
        for line, label in enumerate(labels):
            if line:
                train.add_block(gx_flyback, gy_blip)
            train.add_block(gx, adc, label, pp.make_label('REV', 0), pp.make_label('SEG', 0))
        time_to_center = n_before_center * (gx.end + max(gx_flyback.end, gy_blip.end))
    else:
        raise ValueError(f"The readout type is 'symmetric' or 'flyback', got {readout_type!r}")
    train.add_block(pp.make_trapezoid('z', area=4 * delta_ky * n_readout, system=system))
    time_to_center += adc.delay if ramp_sampling else gx.rise_time
    time_to_center += adc.dwell * (n_samples / 2 + 0.5)
    definitions: dict[str, object] = {}
    if ramp_sampling:
        definitions['TargetGriddedSamples'] = n_readout * oversampling
        definitions['TrapezoidGriddingParameters'] = [
            gx.rise_time,
            gx.flat_time,
            gx.fall_time,
            adc.delay - gx.delay,
            adc.num_samples * adc.dwell,
        ]
    return EpiReadout(gx, adc, gx_pre, gy_pre, train, float(time_to_center), definitions)


def epi_noise_scan(adc: pp.ADC, system: pp.Opts) -> pp.Sequence:
    """Get an ADC without RF for a noise measurement, labelled ``NOISE``, in a block on the block raster."""
    scan = pp.Sequence(system=system)
    scan.add_block(pp.make_label('LIN', 0), pp.make_label('SLC', 0), pp.make_label('NOISE', True))
    scan.add_block(adc, pp.make_delay(round_to_raster(adc.end, system.block_duration_raster, 'ceil')))
    scan.add_block(pp.make_label('NOISE', False))
    scan.add_block(pp.make_delay(system.rf_dead_time))
    return scan


def epi_navigator(
    epi: EpiReadout, gz_rewinder: pp.TrapezoidGradient, n_navigators: int, center_line: int, sign: int, system: pp.Opts
) -> pp.Sequence:
    """Get readouts without phase encoding for phase correction, labelled ``NAV``.

    The first block plays the slice rewinder with the readout pre-phaser times `sign`.
    """
    gz_rewinder, gx_pre = pp.align(left=[gz_rewinder], right=[epi.gx_pre])
    navigators = pp.Sequence(system=system)
    navigators.add_block(
        gz_rewinder, pp.scale_grad(gx_pre, sign), pp.make_label('NAV', 1), pp.make_label('LIN', center_line)
    )
    for n in range(n_navigators):
        gx_sign = sign * (-1) ** n
        navigators.add_block(
            pp.scale_grad(epi.gx, gx_sign),
            epi.adc,
            pp.make_label('REV', gx_sign < 0),
            pp.make_label('SEG', gx_sign < 0),
        )
    return navigators
