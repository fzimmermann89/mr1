"""Central differences through the public sequence-to-signal path."""

import pytest
import torch

from mr1 import PDGSignalModel
from mr1.pdg import Pruning
from tests.sequences import flash


@pytest.mark.parametrize('parameter', ['t1', 't2', 'rf_shape', 'rf_phase', 'gradient', 'delay'])
def test_complex_signal_derivative(parameter: str) -> None:
    seq = flash(4)
    model = PDGSignalModel(seq, voxel_shape='point', pruning=Pruning.none(), rebuild='never')
    rf = seq[0].rf
    waveform, phase = rf.signal, rf.phase_offset
    amplitude, delay = seq[2].gx.amplitude, seq[2].adc.delay

    def loss(step: torch.Tensor) -> torch.Tensor:
        if parameter == 'rf_shape':
            rf.signal = waveform * (1 + step * torch.linspace(0.2, 1, rf.signal.numel()))
        elif parameter == 'rf_phase':
            rf.phase_offset = phase + step
        elif parameter == 'gradient':
            seq[2].gx.amplitude = amplitude * (1 + step)
        elif parameter == 'delay':
            seq[2].adc.delay = delay + 1e-5 * step
        m0 = torch.zeros(1, 4, 4)
        m0[0, 1, 3], m0[0, 3, 0] = 1, 0.3
        t2 = 0.04 * (1 + step) if parameter == 't2' else torch.tensor(0.04)
        t1 = 0.1 * (1 + step) if parameter == 't1' else torch.tensor(0.8)
        signal = model(m0, t1, t2, b0=torch.tensor(37.0))[0].flatten()
        return (signal.real * torch.linspace(-1, 1, len(signal)) + 0.4 * signal.imag).sum()

    step = torch.tensor(0.0, requires_grad=True)
    (derivative,) = torch.autograd.grad(loss(step), step)
    h = torch.tensor(0.0005 if parameter == 'gradient' else 0.01)
    difference = (loss(h) - loss(-h)) / (2 * h)
    torch.testing.assert_close(derivative, difference, atol=2e-6, rtol=0.01)


def test_point_spin_visible_above_grid_nyquist() -> None:
    from mr1.seq import ADC, Block, Sequence
    from tests.helper import excitation, trapezoid

    seq = Sequence(
        [excitation(), Block(gx=trapezoid(100, 1e-3)), Block(adc=ADC(num_samples=2, dwell=1e-5))],
        definitions={'FOV': [0.2, 0.2, 0.005]},
    )
    model = PDGSignalModel(seq, voxel_shape='point')
    signal = model(torch.ones(1, 1, 1), torch.tensor(1.0), torch.tensor(0.1))[0]
    assert signal.abs().min() > 0.98


def test_point_grid_flash_spoiler_rephasing() -> None:
    density = torch.linspace(0.4, 1, 4).expand(1, 4, 4)
    seq = flash(4)
    tissue = (density, torch.tensor(0.8), torch.tensor(0.08))
    signal = PDGSignalModel(seq, voxel_shape='point')(*tissue)[0]
    reference = PDGSignalModel(seq, voxel_shape='point', pruning=Pruning.none())(*tissue)[0]
    assert (signal - reference).norm() < 0.01 * reference.norm()


def test_box_voxel_spoiler_sidelobe_survives_pruning() -> None:
    from mr1.seq import ADC, Block, Sequence
    from tests.helper import excitation, trapezoid

    # 7.5 cycles/m across a 0.2 m box gives sinc(1.5), in its first negative sidelobe.
    seq = Sequence(
        [excitation(), Block(gx=trapezoid(7.5, 1e-3)), Block(adc=ADC(num_samples=2, dwell=1e-5))],
        definitions={'FOV': [0.2, 0.2, 0.005]},
    )
    tissue = (torch.ones(1, 1, 1), torch.tensor(1.0), torch.tensor(0.1))
    point = PDGSignalModel(seq, voxel_shape='point')(*tissue)[0]
    box = PDGSignalModel(seq, voxel_shape='box')(*tissue)[0]
    torch.testing.assert_close(box, point * torch.sinc(torch.tensor(1.5)))
