"""System limits and timing of the scanner, like ``pypulseq.Opts``."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, overload

import torch

GAMMA = 42.576e6
"""Gyromagnetic ratio of hydrogen [Hz/T]."""

RASTERS = {
    'GradientRasterTime': 'grad_raster_time',
    'RadiofrequencyRasterTime': 'rf_raster_time',
    'AdcRasterTime': 'adc_raster_time',
    'BlockDurationRaster': 'block_duration_raster',
}
"""Pulseq raster definitions mapped to `Opts` attribute names."""


class Rasters(NamedTuple):
    """The raster times of a system [s], see `Opts.rasters`."""

    adc: float
    """ADC dwell time raster."""
    rf: float
    """RF raster."""
    grad: float
    """Gradient raster."""
    block: float
    """Block duration raster."""


RoundingMethod = Literal['round', 'ceil', 'floor']
"""How `round_to_raster` rounds."""


def _to_hz(value: float, unit: str, gamma: float, slew: bool) -> float:
    """Convert a gradient to Hz/m, or a slew rate to Hz/m/s, from `unit`."""
    if slew:
        factors = {'Hz/m/s': 1.0, 'mT/m/ms': gamma, 'T/m/s': gamma, 'rad/ms/mm/ms': 1e9 / (2 * math.pi)}
    else:
        factors = {'Hz/m': 1.0, 'mT/m': 1e-3 * gamma, 'rad/ms/mm': 1e6 / (2 * math.pi)}
    if unit not in factors:
        raise ValueError(f'Unknown {"slew" if slew else "gradient"} unit {unit!r}, use one of {sorted(factors)}')
    return value * factors[unit]


_RASTER_TOLERANCE = 1e-9
"""Tolerance in raster steps for ``'ceil'`` and ``'floor'``, so that rounding errors do not add a step."""


@overload
def round_to_raster(value: float, raster: float | None, method: RoundingMethod = 'round') -> float: ...
@overload
def round_to_raster(value: torch.Tensor, raster: float | None, method: RoundingMethod = 'round') -> torch.Tensor: ...
def round_to_raster(
    value: float | torch.Tensor, raster: float | None, method: RoundingMethod = 'round'
) -> float | torch.Tensor:
    """Round a time to a raster, with a straight-through gradient for tensors.

    A tensor is rounded in float64, and its gradient passes through the rounding unchanged:
    ``value + (rounded - value).detach()``. ``'ceil'`` and ``'floor'`` allow for rounding errors of
    1e-9 raster steps.

    Parameters
    ----------
    value
        Time [s], a number or a tensor.
    raster
        Raster [s]; None: continuous, the value is returned unchanged.
    method
        ``'round'`` to the nearest step, ``'ceil'`` up or ``'floor'`` down.

    Returns
    -------
        The time on the raster: a float for a number, a float64 tensor for a tensor.
    """
    if method not in ('round', 'ceil', 'floor'):
        raise ValueError(f"The rounding method is 'round', 'ceil' or 'floor', got {method!r}")
    if not isinstance(value, torch.Tensor):
        if raster is None:
            return float(value)
        steps = float(value) / raster
        if method == 'ceil':
            return math.ceil(steps - _RASTER_TOLERANCE) * raster
        if method == 'floor':
            return math.floor(steps + _RASTER_TOLERANCE) * raster
        return round(steps) * raster
    value = value.to(torch.float64)
    if raster is None:
        return value
    steps = value.detach() / raster
    if method == 'ceil':
        steps = torch.ceil(steps - _RASTER_TOLERANCE)
    elif method == 'floor':
        steps = torch.floor(steps + _RASTER_TOLERANCE)
    else:
        steps = torch.round(steps)
    return value + (steps * raster - value).detach()


@dataclass(init=False, frozen=True)
class Opts:
    """System limits: maximum gradient and slew rate, raster times and RF and ADC dead times, SI units.

    Accepts the arguments of ``pypulseq.Opts``; gradient and slew limits are converted to Hz/m and Hz/m/s.
    The default dead and ringdown times are those of a typical Siemens scanner, not pypulseq's zeros.
    A raster time of None is continuous: times are not rounded to it, see `continuous`.
    """

    max_grad: float
    """Maximum gradient amplitude [Hz/m]."""
    max_slew: float
    """Maximum slew rate [Hz/m/s]."""
    rf_dead_time: float
    """Time before an RF pulse that the RF system needs [s]."""
    rf_ringdown_time: float
    """Time after an RF pulse that the RF system needs [s]."""
    adc_dead_time: float
    """Time before and after the ADC samples that the receiver needs [s]."""
    adc_raster_time: float | None
    """ADC dwell time raster [s]; None: continuous."""
    rf_raster_time: float | None
    """RF raster time [s]; None: continuous."""
    grad_raster_time: float | None
    """Gradient raster time [s]; None: continuous."""
    block_duration_raster: float | None
    """Block duration raster [s]; None: continuous."""
    gamma: float
    """Gyromagnetic ratio [Hz/T]."""
    b0: float
    """Main field [T]."""

    def __init__(
        self,
        max_grad: float | None = None,
        max_slew: float | None = None,
        grad_unit: str = 'Hz/m',
        slew_unit: str = 'Hz/m/s',
        rf_dead_time: float = 100e-6,
        rf_ringdown_time: float = 30e-6,
        adc_dead_time: float = 10e-6,
        adc_raster_time: float | None = 100e-9,
        rf_raster_time: float | None = 1e-6,
        grad_raster_time: float | None = 10e-6,
        block_duration_raster: float | None = 10e-6,
        gamma: float = GAMMA,
        b0: float = 1.5,
    ) -> None:
        """Create system limits.

        Parameters
        ----------
        max_grad, max_slew
            Maximum gradient amplitude and slew rate, in `grad_unit` and `slew_unit`.
            None: 40 mT/m and 170 T/m/s.
        grad_unit
            ``'Hz/m'``, ``'mT/m'`` or ``'rad/ms/mm'``.
        slew_unit
            ``'Hz/m/s'``, ``'T/m/s'``, ``'mT/m/ms'`` or ``'rad/ms/mm/ms'``.
        rf_dead_time, rf_ringdown_time, adc_dead_time
            RF and receiver dead times [s]. The defaults are typical of Siemens scanners (pypulseq's are 0);
            the RF dead time must cover the coil control lead time of the scanner and coil.
        adc_raster_time, rf_raster_time, grad_raster_time, block_duration_raster
            Raster times [s]; None: continuous. Without an RF or gradient raster, pulses and arbitrary
            gradients need an explicit `dwell`, and a sequence needs `mr1.seq.Sequence.snap` before writing.
        gamma
            Gyromagnetic ratio [Hz/T].
        b0
            Main field [T].
        """
        _to_hz(1.0, grad_unit, 1.0, slew=False)
        _to_hz(1.0, slew_unit, 1.0, slew=True)
        resolved_grad = 40e-3 * abs(gamma) if max_grad is None else _to_hz(max_grad, grad_unit, abs(gamma), slew=False)
        resolved_slew = 170 * abs(gamma) if max_slew is None else _to_hz(max_slew, slew_unit, abs(gamma), slew=True)
        for name, value in (('max_grad', resolved_grad), ('max_slew', resolved_slew)):
            if not value > 0:
                raise ValueError(f'{name} must be positive, got {value}')
        for name, value in (
            ('adc_raster_time', adc_raster_time),
            ('rf_raster_time', rf_raster_time),
            ('grad_raster_time', grad_raster_time),
            ('block_duration_raster', block_duration_raster),
        ):
            if value is not None and not (math.isfinite(value) and value > 0):
                raise ValueError(f'{name} must be finite and positive or None, got {value}')
        for name, value in (
            ('rf_dead_time', rf_dead_time),
            ('rf_ringdown_time', rf_ringdown_time),
            ('adc_dead_time', adc_dead_time),
        ):
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f'{name} must be finite and nonnegative, got {value}')
        values = {
            'max_grad': resolved_grad,
            'max_slew': resolved_slew,
            'rf_dead_time': rf_dead_time,
            'rf_ringdown_time': rf_ringdown_time,
            'adc_dead_time': adc_dead_time,
            'adc_raster_time': adc_raster_time,
            'rf_raster_time': rf_raster_time,
            'grad_raster_time': grad_raster_time,
            'block_duration_raster': block_duration_raster,
            'gamma': gamma,
            'b0': b0,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)  # frozen

    @classmethod
    def continuous(cls, **limits: Any) -> Opts:
        """Get system limits without rasters, for optimizing times continuously.

        Parameters
        ----------
        limits
            The other arguments of `Opts`, e.g. ``max_grad`` and the dead times.

        Returns
        -------
            Limits whose four raster times are None.
        """
        return cls(
            adc_raster_time=None, rf_raster_time=None, grad_raster_time=None, block_duration_raster=None, **limits
        )

    @property
    def rasters(self) -> Rasters | None:
        """The raster times [s]; None if any of them is continuous."""
        adc, rf, grad, block = (
            self.adc_raster_time,
            self.rf_raster_time,
            self.grad_raster_time,
            self.block_duration_raster,
        )
        if adc is None or rf is None or grad is None or block is None:
            return None
        return Rasters(adc, rf, grad, block)

    @property
    def larmor_frequency(self) -> float:
        """Larmor frequency [Hz]: ``gamma * b0``."""
        return self.gamma * self.b0
