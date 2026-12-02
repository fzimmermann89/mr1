# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Magnetization preparations: inversion, T2 preparation and spin lock, each followed by a spoiler.

Each preparation is a `mr1.seq.Sequence` to add with ``seq += prep``; its duration is ``prep.duration``.
"""

import math

import mr1.seq as pp
from mr1.library.parts.system import GYROMAGNETIC_RATIO
from mr1.library.parts.timing import wait
from mr1.seq.system import round_to_raster


def _spoiler(system: pp.Opts, ramp_time: float, flat_time: float) -> pp.TrapezoidGradient:
    """Get a slice-direction spoiler at 40 % of the maximum gradient, as after the preparations."""
    return pp.make_trapezoid(
        'z', amplitude=0.4 * system.max_grad, flat_time=flat_time, rise_time=ramp_time, system=system
    )


def inversion_prep(
    system: pp.Opts,
    *,
    rf_duration: float = 10.24e-3,
    mu: float = 4.9,
    spoiler_ramp_time: float = 6e-4,
    spoiler_flat_time: float = 8.4e-3,
) -> tuple[pp.Sequence, float]:
    """Get an adiabatic (hyperbolic secant) inversion followed by a spoiler.

    Returns the preparation and the time from the center of the inversion pulse to the end of the spoiler [s].
    """
    rf = pp.make_adiabatic_pulse(
        'hypsec',
        adiabaticity=6,
        beta=800,
        mu=mu,
        delay=system.rf_dead_time,
        duration=rf_duration,
        system=system,
        use='inversion',
    )
    prep = pp.Sequence([pp.Block(rf=rf), pp.Block(gz=_spoiler(system, spoiler_ramp_time, spoiler_flat_time))])
    return prep, float(prep.duration - rf.delay - rf.duration / 2)


def _block_pulse(system: pp.Opts, flip_angle: float, duration: float, phase_offset: float = 0.0) -> pp.Block:
    """Get a block with a hard pulse [rad] after the RF dead time."""
    rf = pp.make_block_pulse(
        flip_angle,
        delay=system.rf_dead_time,
        duration=duration,
        phase_offset=phase_offset,
        system=system,
        use='preparation',
    )
    return pp.Block(rf=rf)


def _composite_refocusing(system: pp.Opts, duration_180: float, negative: bool = False) -> tuple[pp.Sequence, float]:
    """Get a 90°x, ±180°y, 90°x composite refocusing pulse.

    Returns the pulses and the time from the refocusing point (the center of the 180° pulse) to their end [s].
    """
    phase = math.pi if negative else 0.0
    pulse_90 = _block_pulse(system, math.pi / 2, duration_180 / 2, phase)
    pulses = pp.Sequence([pulse_90, _block_pulse(system, math.pi, duration_180, phase + math.pi / 2), pulse_90])
    time_since_refocusing = (
        duration_180 / 2 + system.rf_ringdown_time + system.rf_dead_time + duration_180 / 2 + system.rf_ringdown_time
    )
    return pulses, time_since_refocusing


def t2_prep(
    system: pp.Opts,
    echo_time: float,
    *,
    duration_180: float = 1e-3,
    spoiler_ramp_time: float = 6e-4,
    spoiler_flat_time: float = 6e-3,
) -> pp.Sequence:
    """Get an MLEV-4 T2 preparation: 90°x, four composite 180°y (+, +, -, -), and a 270°x, -360°x tip-up.

    The echo time runs from the center of the 90° pulse to the center of the 270° pulse [Levitt81, Brittain95].
    A spoiler follows the tip-up.
    """
    refocusing, time_since_refocusing = _composite_refocusing(system, duration_180)
    refocusing_negative, _ = _composite_refocusing(system, duration_180, negative=True)
    refocusing_duration = float(refocusing.duration)
    tau1 = (
        echo_time / 8
        - duration_180 / 4  # second half of the 90° excitation
        - system.rf_ringdown_time
        - system.rf_dead_time
        - duration_180 / 2  # first 90° of the composite pulse
        - system.rf_ringdown_time
        - system.rf_dead_time
        - duration_180 / 2  # first half of the 180°
    )
    tau2 = echo_time / 4 - time_since_refocusing - (refocusing_duration - time_since_refocusing)
    tau3 = echo_time / 8 - time_since_refocusing - system.rf_dead_time - duration_180 / 2 * 3 / 2
    tau1, tau2, tau3 = (round_to_raster(tau, system.block_duration_raster) for tau in (tau1, tau2, tau3))
    if min(tau1, tau2, tau3) < 0:
        raise ValueError(f'Echo time {echo_time * 1000:.2f} ms is too short for the T2 preparation.')

    return (
        pp.Sequence([_block_pulse(system, math.pi / 2, duration_180 / 2)])
        + wait(tau1)
        + refocusing
        + wait(tau2)
        + refocusing
        + wait(tau2)
        + refocusing_negative
        + wait(tau2)
        + refocusing_negative
        + wait(tau3)
        + [
            _block_pulse(system, 3 * math.pi / 2, duration_180 / 2 * 3),
            _block_pulse(system, -2 * math.pi, duration_180 * 2),
            pp.Block(gz=_spoiler(system, spoiler_ramp_time, spoiler_flat_time)),
        ]
    )


def t1rho_prep(
    system: pp.Opts,
    spin_lock_time: float,
    *,
    duration_90: float = 2e-3,
    spin_lock_amplitude: float = 5e-6,
    spoiler_ramp_time: float = 6e-4,
    spoiler_flat_time: float = 8.4e-3,
) -> pp.Sequence:
    """Get an on-resonant spin lock: 90°(+y) tip-down, spin lock along x [T], 90°(-y) tip-up, spoiler."""

    def tip(phase: float) -> pp.Block:
        return pp.Block(
            rf=pp.make_sinc_pulse(
                math.pi / 2,
                delay=system.rf_dead_time,
                duration=duration_90,
                phase_offset=phase,
                system=system,
                use='preparation',
            )
        )

    spin_lock = pp.make_block_pulse(
        2 * math.pi * GYROMAGNETIC_RATIO * spin_lock_time * spin_lock_amplitude,
        delay=system.rf_dead_time,
        duration=spin_lock_time,
        system=system,
        use='preparation',
    )
    return pp.Sequence(
        [
            tip(math.pi / 2),
            pp.Block(rf=spin_lock),
            tip(-math.pi / 2),
            pp.Block(gz=_spoiler(system, spoiler_ramp_time, spoiler_flat_time)),
        ]
    )
