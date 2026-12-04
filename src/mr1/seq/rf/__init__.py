"""RF pulse design and verification, in torch.

Use it as ``import mr1.seq as pp; pp.rf.slr(...)``, so that it does not collide with a
variable named ``rf``.

Conventions: profiles are complex flip angles ``θ exp(iφ)`` [rad], a rotation by θ about the
axis at the RF phase φ, as ``make_*_pulse(θ, phase_offset=φ)`` gives on resonance. They are in
Pulseq's sense of rotation, in which the RF phase is defined: spins at the off-resonance ``f`` [Hz]
precess as ``exp(+2πi f t)``, as in scanner data, and from equilibrium the transverse magnetization
is ``Mxy = i sin(θ) exp(iφ)``; the simulation returns the conjugate (see `mr1.pdg.lowering`).
Profiles are referenced to the pulse center (`RF.center`): the free precession before and after it
is removed, as in the simulation. Under a gradient ``G`` [Hz/m] at position ``r`` [m],
``f = G · r + B0``.
Designers return `RF` events whose profile at the RF frequency has the RF phase offset.

Verification

- `profile`: the exact rotation of a pulse with its gradients, off-resonance and B1, as the
  PDG model simulates it, as a `PulseProfile`.
- `slice_select`: the slice-select gradient and rephaser of any pulse, as a `SlicePulse`.

Design

- `slr`: Shinnar-Le Roux pulses for excitation, refocusing, inversion and saturation; linear,
  minimum or maximum phase (centered at their `isodelay`). The transforms are `slr_filter`,
  `b_to_a`, `ab_to_rotation` and `rotation_to_ab`.
- `small_tip`: least squares in the small-tip approximation (`small_tip_matrix`).
- `spsp`: spectral-spatial excitation, a flip angle per frequency band in a slice, on a flyback or
  echo-planar gradient (as the toolbox of Kerr and Larson), as a `SpectralSpatialPulse`. Its parts:
  `Band`, `alias_bands`, `spectral_filter` (minimum-, maximum- or linear-phase multiband filters),
  `spectral_correction` and `verse`.
"""

from mr1.seq.rf._profile import PulseProfile, profile
from mr1.seq.rf._slice import SlicePulse, slice_select
from mr1.seq.rf._slr import ab_to_rotation, b_to_a, firls, isodelay, rotation_to_ab, slr, slr_filter
from mr1.seq.rf._small_tip import small_tip, small_tip_matrix
from mr1.seq.rf._spectral import Band, alias_bands, spectral_correction, spectral_filter
from mr1.seq.rf._spsp import SpectralSpatialPulse, spsp
from mr1.seq.rf._verse import verse

__all__ = [
    'Band',
    'PulseProfile',
    'SlicePulse',
    'SpectralSpatialPulse',
    'ab_to_rotation',
    'alias_bands',
    'b_to_a',
    'firls',
    'isodelay',
    'profile',
    'rotation_to_ab',
    'slice_select',
    'slr',
    'slr_filter',
    'small_tip',
    'small_tip_matrix',
    'spectral_correction',
    'spectral_filter',
    'spsp',
    'verse',
]
