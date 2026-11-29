"""Tests for mr2 trajectories of sequences and gradients from trajectories."""

import math

import numpy as np
import pypulseq as pp
import pytest
import torch
from mr2.data import Rotation, SpatialDimension

from mr1.seq import ADC, Block, Label, Opts, Sequence, make_adc, make_trapezoid
from mr1.seq.trajectory import traj_to_grad
from tests.helper import N, excitation


def test_rotated_radial_spokes() -> None:
    system = Opts()
    gx = make_trapezoid('x', flat_area=32 / 0.2, flat_time=1e-3, system=system)
    pre = make_trapezoid('x', area=-float(gx.area) / 2, duration=1e-3, system=system)
    adc = make_adc(32, duration=1e-3, delay=float(gx.rise_time), system=system)
    seq = Sequence(system=system)
    angles = torch.arange(4) * math.pi / 4
    for spoke, angle in enumerate(angles):
        rotation = Rotation.from_matrix(_about_z(float(angle)))
        seq.append(excitation())
        seq.add_block(pre, rotation)
        seq.add_block(gx, adc, rotation, Label('LIN', spoke))
    seq.definitions['FOV'] = [0.2, 0.2, 0.005]
    traj = seq.trajectory()
    kx, ky = traj.kx[:, 0, 0, :, -1].flatten(), traj.ky[:, 0, 0, :, -1].flatten()  # last sample of each spoke
    torch.testing.assert_close(torch.atan2(ky, kx), angles.double(), atol=1e-6, rtol=0)
    del seq.definitions['FOV']
    with pytest.raises(ValueError, match='FOV definition'):
        seq.trajectory()


def _about_z(angle: float) -> torch.Tensor:
    """Rotation about z by `angle` (x toward y) in mr2's (z, y, x) order."""
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([[1, 0, 0], [0, c, s], [0, -s, c]], dtype=torch.float64)


def test_traj_to_grad() -> None:
    k = np.cumsum(np.random.default_rng(0).normal(size=(3, 50)), axis=1)
    g, slew = traj_to_grad(torch.tensor(k), 1e-5)
    expected_g, expected_slew = pp.traj_to_grad(k, 1e-5)
    np.testing.assert_allclose(g.numpy(), expected_g)
    np.testing.assert_allclose(slew.numpy(), expected_slew)
    dwell = 1e-5
    readout = make_trapezoid('x', flat_area=N / 0.2, flat_time=N * dwell)
    seq = Sequence(
        [
            excitation(),
            Block.from_events(readout, ADC(num_samples=N, dwell=dwell, delay=readout.rise_time)),
        ]
    )
    seq.definitions['FOV'] = [0.2, 0.2, 0.005]
    gradient, _ = traj_to_grad(seq.trajectory(), dwell, SpatialDimension(0.005, 0.2, 0.2))
    torch.testing.assert_close(gradient.x, torch.full_like(gradient.x, 1 / (0.2 * dwell)), rtol=1e-6, atol=1e-3)
