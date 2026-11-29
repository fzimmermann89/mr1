# Follows mrseq (https://github.com/PTB-MR/mrseq), Apache-2.0, modified.
"""The default system limits of the sequences."""

import mr1.seq as pp

SYSTEM = pp.Opts(
    max_grad=30,
    grad_unit='mT/m',
    max_slew=120,
    slew_unit='T/m/s',
    rf_ringdown_time=30e-6,
    rf_dead_time=100e-6,
    adc_dead_time=10e-6,
)
"""The default system limits of the examples."""


GYROMAGNETIC_RATIO = 42.5764e6
"""Gyromagnetic ratio / 2 pi of 1H in water [Hz/T]."""
