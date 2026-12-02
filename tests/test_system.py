"""Tests for `mr1.seq.system`: rounding to the rasters."""

import pytest
import torch

from mr1.seq import round_to_raster


def test_numbers_round_to_the_raster() -> None:
    assert round_to_raster(23e-6, 10e-6) == pytest.approx(20e-6)
    assert round_to_raster(23e-6, 10e-6, 'ceil') == pytest.approx(30e-6)
    assert round_to_raster(27e-6, 10e-6, 'floor') == pytest.approx(20e-6)
    assert round_to_raster(3 * 0.1, 0.1, 'ceil') == pytest.approx(0.3)  # 3.0000000000000004 steps: no extra step
    assert round_to_raster(0.7, 0.1, 'floor') == pytest.approx(0.7)  # 6.999999999999999 steps: no step less
    assert round_to_raster(23e-6, None) == 23e-6 and isinstance(round_to_raster(1, 1e-5), float)
    with pytest.raises(ValueError, match='rounding method'):
        round_to_raster(1e-3, 1e-5, 'up')  # type: ignore[arg-type]


@pytest.mark.parametrize('method', ['round', 'ceil', 'floor'])
def test_tensors_round_with_a_straight_through_gradient(method: str) -> None:
    value = torch.tensor(23.4e-6, dtype=torch.float64, requires_grad=True)
    rounded = round_to_raster(value, 10e-6, method)  # type: ignore[arg-type]
    assert float(rounded.detach()) == pytest.approx(round_to_raster(23.4e-6, 10e-6, method))  # type: ignore[arg-type]
    (gradient,) = torch.autograd.grad(3 * rounded, value)
    assert float(gradient) == 3.0
    assert round_to_raster(value, None) is value


def test_float32_tensors_round_in_float64() -> None:
    late = torch.tensor(10.0 + 7e-6, dtype=torch.float32)  # float32 resolves about 1 us at 10 s
    rounded = round_to_raster(late, 1e-6)
    assert rounded.dtype == torch.float64
    assert float(rounded) == pytest.approx(round_to_raster(float(late), 1e-6), abs=1e-12)
