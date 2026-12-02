# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Single-shot EPI: the readout train with its pre-phasers, navigators and a noise scan."""

import math
from dataclasses import dataclass
from typing import Literal

import mr1.seq as pp
from mr1.library.parts.timing import Time
from mr1.seq.system import round_to_raster


@dataclass(frozen=True)
class EpiReadout:
    """A single-shot EPI readout and its parts."""

    gx: pp.TrapezoidGradient
    adc: pp.ADC
    gx_pre: pp.TrapezoidGradient
    gy_pre: pp.TrapezoidGradient
    train: pp.Sequence
    """The readouts after the pre-phasers, labelled ``LIN``, ``REV`` and ``SEG``, and a spoiler."""
    time_to_center: Time
    """Time from the start of `train` to the k-space center [s]."""
    definitions: pp.Definitions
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
    blip_duration = math.ceil(2 * math.sqrt(delta_ky / system.max_slew) / 10e-6 / 2) * 10e-6 * 2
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
    dwell = round_to_raster(float(delta_kx / gx.amplitude), system.adc_raster_time)
    n_samples = round(readout_time / dwell / 4) * 4
    adc_delay = gx.rise_time + gx.flat_time / 2 - dwell * (n_samples / 2 + 0.5) + dwell / 2
    adc = pp.make_adc(n_samples, dwell=dwell, delay=round_to_raster(adc_delay, system.rf_raster_time), system=system)

    n_after_center = math.ceil(n_phase_encoding / 2 + 1)
    n_before_center = max(1, math.ceil(partial_fourier * n_phase_encoding) - n_after_center)
    n_lines = n_before_center + n_after_center
    gx_pre = pp.make_trapezoid('x', area=-gx.area / 2, system=system)
    gy_pre = pp.make_trapezoid('y', area=-n_before_center * delta_ky, system=system)
    gx_pre, gy_pre = pp.align(right=[gx_pre, gy_pre])

    labels = [pp.make_label('LIN', 0)] + [pp.make_label('LIN', 1, 'INC')] * (n_lines - 1)
    if readout_type == 'symmetric':
        first_half, second_half = pp.split_gradient_at(gy_blip, blip_duration / 2, system=system)
        blip_up, blip_down, _ = pp.align(right=first_half, left=[second_half, gx])
        blips = [blip_up] + [pp.add_gradients([blip_down, blip_up], system=system)] * (n_lines - 2) + [blip_down]
        gx_reversed = pp.scale_grad(gx, -1)
        train = pp.Sequence(
            [
                pp.Block.from_events(
                    gx_reversed if reverse else gx,
                    blip,
                    adc,
                    label,
                    pp.make_label('REV', reverse),
                    pp.make_label('SEG', reverse),
                )
                for reverse, blip, label in zip([line % 2 == 1 for line in range(n_lines)], blips, labels, strict=True)
            ]
        )
        time_to_center = n_before_center * gx.end
    elif readout_type == 'flyback':
        flyback = pp.Block(gx=pp.make_trapezoid('x', area=-gx.area, system=system), gy=gy_blip)
        train = pp.Sequence()
        for line, label in enumerate(labels):
            if line:
                train.append(flyback)
            train.add_block(gx, adc, label, pp.make_label('REV', 0), pp.make_label('SEG', 0))
        time_to_center = n_before_center * (gx.end + flyback.duration)
    else:
        raise ValueError(f"The readout type is 'symmetric' or 'flyback', got {readout_type!r}")
    train.append(pp.Block(gz=pp.make_trapezoid('z', area=4 * delta_ky * n_readout, system=system)))
    time_to_center += adc.delay if ramp_sampling else gx.rise_time
    time_to_center += adc.dwell * (n_samples / 2 + 0.5)
    definitions = pp.Definitions()
    if ramp_sampling:
        definitions['TargetGriddedSamples'] = n_readout * oversampling
        parameters = gx.rise_time, gx.flat_time, gx.fall_time, adc.delay - gx.delay, adc.num_samples * adc.dwell
        definitions['TrapezoidGriddingParameters'] = [float(p) for p in parameters]
    return EpiReadout(gx, adc, gx_pre, gy_pre, train, time_to_center, definitions)


def epi_noise_scan(adc: pp.ADC, system: pp.Opts) -> pp.Sequence:
    """Get an ADC without RF for a noise measurement, labelled ``NOISE``, in a block on the block raster."""
    return pp.Sequence(
        [
            pp.Block(labels=(pp.make_label('LIN', 0), pp.make_label('SLC', 0), pp.make_label('NOISE', True))),
            pp.Block(adc=adc, min_duration=round_to_raster(adc.end, system.block_duration_raster, 'ceil')),
            pp.Block(labels=(pp.make_label('NOISE', False),)),
            pp.Block(min_duration=system.rf_dead_time),
        ]
    )


def epi_navigator(
    epi: EpiReadout, gz_rewinder: pp.TrapezoidGradient, n_navigators: int, center_line: int, sign: int
) -> pp.Sequence:
    """Get readouts without phase encoding for phase correction, labelled ``NAV``.

    The first block plays the slice rewinder with the readout pre-phaser times `sign`.
    """
    gz_rewinder, gx_pre = pp.align(left=[gz_rewinder], right=[epi.gx_pre])
    labels = pp.make_label('NAV', 1), pp.make_label('LIN', center_line)
    first = pp.Block(gx=pp.scale_grad(gx_pre, sign), gz=gz_rewinder, labels=labels)

    def navigator(gx_sign: int) -> pp.Block:
        reverse = gx_sign < 0
        labels = pp.make_label('REV', reverse), pp.make_label('SEG', reverse)
        return pp.Block(gx=pp.scale_grad(epi.gx, gx_sign), adc=epi.adc, labels=labels)

    return pp.Sequence([first] + [navigator(sign * (-1) ** n) for n in range(n_navigators)])
