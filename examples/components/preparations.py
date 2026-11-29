# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""Magnetization preparations: inversion, T2 preparation and spin lock, each followed by a spoiler.

Each preparation is a `mr1.seq.Sequence` to add with ``seq += prep``; its duration is ``prep.duration``.
"""

import numpy as np

import mr1.seq as pp

from .system import GYROMAGNETIC_RATIO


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
    prep = pp.Sequence(system=system)
    prep.add_block(rf)
    prep.add_block(_spoiler(system, spoiler_ramp_time, spoiler_flat_time))
    return prep, float(prep.duration) - system.rf_dead_time - rf_duration / 2


def _block_pulse(system: pp.Opts, flip_angle: float, duration: float, phase_offset: float = 0.0) -> pp.RF:
    return pp.make_block_pulse(
        flip_angle,
        delay=system.rf_dead_time,
        duration=duration,
        phase_offset=phase_offset,
        system=system,
        use='preparation',
    )


def _composite_refocusing(system: pp.Opts, duration_180: float, negative: bool = False) -> tuple[pp.Sequence, float]:
    """Get a 90°x, ±180°y, 90°x composite refocusing pulse.

    Returns the pulses and the time from the refocusing point (the center of the 180° pulse) to their end [s].
    """
    phase = 180 if negative else 0
    pulses = pp.Sequence(system=system)
    pulses.add_block(_block_pulse(system, 90 * np.pi / 180, duration_180 / 2, phase * np.pi / 180))
    pulses.add_block(_block_pulse(system, 180 * np.pi / 180, duration_180, (phase + 90) * np.pi / 180))
    pulses.add_block(_block_pulse(system, 90 * np.pi / 180, duration_180 / 2, phase * np.pi / 180))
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
    if min(tau1, tau2, tau3) < 0:
        raise ValueError(f'Echo time {echo_time * 1000:.2f} ms is too short for the T2 preparation.')

    prep = pp.Sequence(system=system)
    prep.add_block(_block_pulse(system, np.pi / 2, duration_180 / 2))
    prep.add_block(pp.make_delay(tau1))
    for i, pulse in enumerate((refocusing, refocusing, refocusing_negative, refocusing_negative)):
        if i:
            prep.add_block(pp.make_delay(tau2))
        prep += pulse
    prep.add_block(pp.make_delay(tau3))
    prep.add_block(_block_pulse(system, 3 * np.pi / 2, duration_180 / 2 * 3))
    prep.add_block(_block_pulse(system, -2 * np.pi, duration_180 * 2))
    prep.add_block(_spoiler(system, spoiler_ramp_time, spoiler_flat_time))
    return prep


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

    def tip(phase: float) -> pp.RF:
        return pp.make_sinc_pulse(
            np.pi / 2,
            delay=system.rf_dead_time,
            duration=duration_90,
            phase_offset=phase,
            system=system,
            use='preparation',
        )

    spin_lock = pp.make_block_pulse(
        2 * np.pi * GYROMAGNETIC_RATIO * spin_lock_time * spin_lock_amplitude,
        delay=system.rf_dead_time,
        duration=spin_lock_time,
        system=system,
        use='preparation',
    )
    prep = pp.Sequence(system=system)
    prep.add_block(tip(np.pi / 2))
    prep.add_block(spin_lock)
    prep.add_block(tip(-np.pi / 2))
    prep.add_block(_spoiler(system, spoiler_ramp_time, spoiler_flat_time))
    return prep
